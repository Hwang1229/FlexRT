/* ---------------------------------------------------------------------
 *
 * coupling/exchange_mpi.h: the parallel exchange between the fluid forest
 * (D = SD, typically 2) and the transport forest (D = 4 axisymmetric, 5 in
 * three dimensions), each partitioned along its own space-filling curve.
 *
 * The map is built once, from the two forests only:
 *
 *   1. The local transport leaves are grouped by their spatial box (a
 *      "group" = the leaves of the same spatial cell, one per direction).
 *      The groups are numbered globally (one offset per rank, no global
 *      array).
 *   2. Every group sends its spatial cell to the fluid ranks that own a
 *      point of that box. The ranks owning a box are exactly the ranks of
 *      the interval [owner(first point), owner(last point)] of the fluid
 *      curve, because the descendants of a cell are one interval of the
 *      Morton curve.
 *   3. A fluid rank answers with the local leaves meeting the box: one
 *      leaf if the box lies in a leaf (the transport mesh is finer or
 *      equal), the leaves covering it otherwise (the transport mesh is
 *      coarser). The pairs (group, leaf, measure of the intersection) are
 *      known to both sides afterwards.
 *
 * The data paths use those pairs. With `omega` = measure of the
 * intersection / measure of the target box,
 *
 *     target = source_0 + sum_{k > 0} omega_k (source_k - source_0)
 *
 * which is the volume weighted average written in the shifted form: it is
 * exact for a constant field (bitwise) and conserves the extensive
 * quantity  sum_target vol * target = sum_source vol * source  to round off.
 *
 *   fluid -> transport : the fluid leaf densities are sent to the ranks
 *                        that need them; every group averages the leaves
 *                        it covers and gives the value to all its leaves.
 *   transport -> fluid : every group sums the densities of its leaves (the
 *                        sum over directions) and sends the sum; every
 *                        fluid leaf averages the groups covering it.
 *
 * Nothing is ever sent to the own rank: the local part of the map is
 * served by direct memory access, and the only collectives are two
 * MPI_Alltoall of one integer per rank during the setup (counts). The
 * memory of every rank is proportional to its own leaves, its own groups
 * and its own pairs, plus one integer per rank.
 *
 * ---------------------------------------------------------------------
 */
#ifndef coupling_exchange_mpi_h
#define coupling_exchange_mpi_h

#include <coupling/tree_map.h>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace coupling
{
  template <int D, int SD = 2>
  class Exchange
  {
  public:
    struct Stats
    {
      std::int64_t transport_leaves   = 0; // local leaves of the transport forest
      std::int64_t groups             = 0; // distinct spatial boxes of those leaves
      std::int64_t fluid_leaves       = 0; // local leaves of the fluid forest
      std::int64_t overlaps           = 0; // pairs of the transport side
      std::int64_t overlaps_fluid     = 0; // pairs of the fluid side
      std::int64_t overlaps_local     = 0; // pairs whose partner is on this rank
      std::int64_t setup_collectives  = 0; // MPI_Alltoall of counts (metadata only)
      std::int64_t setup_messages     = 0; // point-to-point messages of the setup
      std::int64_t setup_bytes        = 0;
      std::int64_t material_messages  = 0; // per call of exchange_material
      std::int64_t material_bytes     = 0;
      std::int64_t radiation_messages = 0; // per call of exchange_radiation
      std::int64_t radiation_bytes    = 0;
      // max over the local fluid leaves of (sum of the measures of the
      // intersections) / (measure of the leaf). 1 when the spatial
      // projections of the transport leaves tile the space; larger when
      // the leaves of different directions are refined to different
      // levels, so that their spatial boxes overlap.
      double        max_coverage       = 0;
    };

    // Both forests must live on the same communicator, and the transport
    // forest must be the product of the shared brick and an angular mesh
    // (hyperforest::product), spatial dimensions first.
    Exchange(const hyperforest::Forest<SD> &   fluid_,
             const hyperforest::Forest<D> &    transport_,
             const hyperforest::ProductIndex & index_,
             const SpatialBrick<SD> &          brick_)
      : fluid(&fluid_)
      , transport(&transport_)
      , index(index_)
      , brick(brick_)
    {
      comm = transport->mpi_comm();
      MPI_Comm_rank(comm, &rank);
      MPI_Comm_size(comm, &nprocs);
      int frank = 0, fsize = 1;
      MPI_Comm_rank(fluid->mpi_comm(), &frank);
      MPI_Comm_size(fluid->mpi_comm(), &fsize);
      if (fsize != nprocs || frank != rank)
        throw std::runtime_error("coupling: the two forests must live on the same communicator");
      if (fluid->connectivity().n_trees() != brick.n_trees())
        throw std::runtime_error("coupling: the fluid forest is not built on the shared brick");
      if (index.nA != brick.n_trees() ||
          index.nA * index.nB != transport->connectivity().n_trees())
        throw std::runtime_error(
          "coupling: the transport forest is not the product of the brick and an angular mesh");
      build_groups();
      build_plan();
    }

    // ------------------------------------------------------ description
    int n_groups() const
    {
      return int(group_cell_.size());
    }
    std::int64_t group_offset() const
    {
      return group_offset_;
    }
    const hyperforest::Cell<SD> &group_cell(const int g) const
    {
      return group_cell_[g];
    }
    double group_volume(const int g) const
    {
      return group_volume_[g];
    }
    std::int32_t group_of_leaf(const std::int32_t t) const
    {
      return leaf_group[t];
    }
    std::int64_t n_groups_global() const
    {
      return n_groups_global_;
    }

    // The pairs of the transport side, in CSR order of the local groups
    // (t_ptr[g] .. t_ptr[g + 1]), sorted by fluid leaf.
    const std::vector<TreeOverlap> &transport_overlaps() const
    {
      return t_ov;
    }
    const std::vector<std::int32_t> &transport_overlap_ptr() const
    {
      return t_ptr;
    }
    // the fluid leaf of every pair above (same order)
    const std::vector<hyperforest::Cell<SD>> &transport_overlap_leaf() const
    {
      return t_leaf;
    }

    // The pairs of the fluid side, in CSR order of the local fluid leaves,
    // sorted by group.
    const std::vector<TreeOverlap> &fluid_overlaps() const
    {
      return f_ov;
    }
    const std::vector<std::int32_t> &fluid_overlap_ptr() const
    {
      return f_ptr;
    }
    // the spatial box of every pair above (same order)
    const std::vector<hyperforest::Cell<SD>> &fluid_overlap_group() const
    {
      return f_group;
    }

    const Stats &stats() const
    {
      return stats_;
    }

    // ---------------------------------------------------------- exchange
    // fluid -> transport: `fluid_in` holds one MaterialCell per local fluid
    // leaf, `transport_out` receives one per local transport leaf (every
    // leaf of a group gets the value of the group's box).
    void exchange_material(const std::vector<MaterialCell> &fluid_in,
                           std::vector<MaterialCell> &      transport_out)
    {
      if (std::int32_t(fluid_in.size()) != fluid->n_local())
        throw std::runtime_error("coupling::exchange_material: wrong number of fluid cells");
      stats_.material_messages = stats_.material_bytes = 0;
      const std::size_t ns = mat_send.size(), nr = mat_recv.size(), nl = mat_local.size();
      std::vector<MaterialCell> sbuf(ns), rbuf(nr);
      for (std::size_t k = 0; k < ns; ++k)
        sbuf[k] = fluid_in[mat_send[k].id - fluid_gfc0];
      send_recv(sbuf.data(), mat_send_cnt, mat_send_disp, rbuf.data(), mat_recv_cnt, mat_recv_disp,
                sizeof(MaterialCell), 201, stats_.material_messages, stats_.material_bytes);

      // the values of the fluid leaves this rank needs: received + local
      std::vector<MaterialCell> vals(nr + nl);
      std::copy(rbuf.begin(), rbuf.end(), vals.begin());
      for (std::size_t k = 0; k < nl; ++k)
        vals[nr + k] = fluid_in[mat_local[k] - fluid_gfc0];

      const int                 G = n_groups();
      std::vector<MaterialCell> gval(G);
      for (int g = 0; g < G; ++g)
        {
          const std::int32_t b = t_ptr[g], e = t_ptr[g + 1];
          if (b == e)
            throw std::logic_error("coupling: a transport group has no fluid leaf");
          const MaterialCell ref = vals[t_slot[b]];
          MaterialCell       acc = ref;
          for (std::int32_t k = b + 1; k < e; ++k)
            {
              const MaterialCell &v  = vals[t_slot[k]];
              const double        om = t_omega[k];
              acc.rho += om * (v.rho - ref.rho);
              acc.T += om * (v.T - ref.T);
              acc.cv += om * (v.cv - ref.cv);
              acc.Z += om * (v.Z - ref.Z);
            }
          gval[g] = acc;
        }
      transport_out.resize(transport->n_local());
      for (std::int32_t t = 0; t < transport->n_local(); ++t)
        transport_out[t] = gval[leaf_group[t]];
    }

    // transport -> fluid: `transport_in` holds one RadiationCell per local
    // transport leaf (a density per unit r-weighted volume of its spatial
    // box), `fluid_out` receives one per local fluid leaf: the sum over the
    // directions of the groups covering the leaf, restricted conservatively.
    void exchange_radiation(const std::vector<RadiationCell> &transport_in,
                            std::vector<RadiationCell> &      fluid_out)
    {
      if (std::int32_t(transport_in.size()) != transport->n_local())
        throw std::runtime_error("coupling::exchange_radiation: wrong number of transport cells");
      stats_.radiation_messages = stats_.radiation_bytes = 0;
      const int G = n_groups();

      // the sum over the leaves of every group (over the directions)
      std::vector<RadiationCell> gsum(G);
      for (std::int32_t t = 0; t < transport->n_local(); ++t)
        {
          RadiationCell &s = gsum[leaf_group[t]];
          const auto    &v = transport_in[t];
          s.q += v.q;
          s.energy_density += v.energy_density;
          s.flux[0] += v.flux[0];
          s.flux[1] += v.flux[1];
          s.force[0] += v.force[0];
          s.force[1] += v.force[1];
        }

      const std::size_t ns = rad_send.size(), nr = rad_recv.size();
      std::vector<RadiationCell> sbuf(ns), rbuf(nr);
      for (std::size_t k = 0; k < ns; ++k)
        sbuf[k] = gsum[rad_send[k].id - group_offset_];
      send_recv(sbuf.data(), rad_send_cnt, rad_send_disp, rbuf.data(), rad_recv_cnt, rad_recv_disp,
                sizeof(RadiationCell), 202, stats_.radiation_messages, stats_.radiation_bytes);

      // the sums of the groups this rank needs: received + local
      std::vector<RadiationCell> vals(nr + std::size_t(G));
      std::copy(rbuf.begin(), rbuf.end(), vals.begin());
      for (int g = 0; g < G; ++g)
        vals[nr + g] = gsum[g];

      fluid_out.resize(fluid->n_local());
      for (std::int32_t f = 0; f < fluid->n_local(); ++f)
        {
          const std::int32_t b = f_ptr[f], e = f_ptr[f + 1];
          if (b == e)
            throw std::logic_error("coupling: a fluid leaf has no transport group");
          // plain weighted sum: the weights of a fluid leaf sum to the number
          // of groups covering it (one per rank holding leaves of the box), not
          // to 1, so the shifted form of the material path cannot be used
          RadiationCell acc;
          for (std::int32_t k = b; k < e; ++k)
            {
              const RadiationCell &v  = vals[f_slot[k]];
              const double         om = f_omega[k];
              acc.q += om * v.q;
              acc.energy_density += om * v.energy_density;
              acc.flux[0] += om * v.flux[0];
              acc.flux[1] += om * v.flux[1];
              acc.force[0] += om * v.force[0];
              acc.force[1] += om * v.force[1];
            }
          fluid_out[f] = acc;
        }
    }

  private:
    struct Query
    {
      hyperforest::Cell<SD> s;
      std::int64_t          gid;
      std::int64_t          key; // smallest global transport leaf of the group
    };
    struct Answer
    {
      hyperforest::Cell<SD> leaf;
      std::int64_t          gid;
      std::int64_t          leaf_global;
      double                volume;
      std::int32_t          kind;
    };
    struct Req
    {
      int          rank;
      std::int64_t id;
    };
    struct TPair
    {
      TreeOverlap            o;
      hyperforest::Cell<SD>  leaf;
    };
    struct FPair
    {
      TreeOverlap           o;
      hyperforest::Cell<SD> group;
      std::int64_t          key;
    };

    static void offsets(const std::vector<int> &cnt, std::vector<int> &disp)
    {
      disp.assign(cnt.size(), 0);
      for (std::size_t r = 1; r < cnt.size(); ++r)
        disp[r] = disp[r - 1] + cnt[r - 1];
    }
    static int total(const std::vector<int> &cnt, const std::vector<int> &disp)
    {
      return cnt.empty() ? 0 : disp.back() + cnt.back();
    }
    static bool req_less(const Req &a, const Req &b)
    {
      return a.rank != b.rank ? a.rank < b.rank : a.id < b.id;
    }
    static void sort_unique(std::vector<Req> &v)
    {
      std::sort(v.begin(), v.end(), req_less);
      v.erase(std::unique(v.begin(), v.end(),
                          [](const Req &a, const Req &b) { return a.rank == b.rank && a.id == b.id; }),
               v.end());
    }
    static std::int32_t find_req(const std::vector<Req> &v, const int r, const std::int64_t id)
    {
      const auto it = std::lower_bound(v.begin(), v.end(), Req{r, id}, req_less);
      if (it == v.end() || it->rank != r || it->id != id)
        throw std::logic_error("coupling: internal error, request not found");
      return std::int32_t(it - v.begin());
    }
    std::vector<int> counts_of(const std::vector<Req> &v) const
    {
      std::vector<int> c(nprocs, 0);
      for (const auto &r : v)
        ++c[r.rank];
      return c;
    }

    // Point to point exchange of one block per rank. The own rank is never
    // a peer: the local part of the map does not go through MPI.
    void send_recv(const void *sbuf, const std::vector<int> &scnt, const std::vector<int> &sdisp,
                   void *rbuf, const std::vector<int> &rcnt, const std::vector<int> &rdisp,
                   const std::size_t elem, const int tag, std::int64_t &nmsg,
                   std::int64_t &nbytes) const
    {
      if (scnt[rank] != 0 || rcnt[rank] != 0)
        throw std::logic_error("coupling: the local part must not be sent through MPI");
      const auto bytes = [&](const int n) {
        const std::int64_t b = std::int64_t(n) * std::int64_t(elem);
        if (b > std::int64_t(std::numeric_limits<int>::max()))
          throw std::runtime_error("coupling: message too large");
        return int(b);
      };
      std::vector<MPI_Request> req;
      req.reserve(2 * nprocs);
      for (int r = 0; r < nprocs; ++r)
        if (rcnt[r] > 0)
          {
            req.emplace_back();
            MPI_Irecv(static_cast<char *>(rbuf) + std::size_t(rdisp[r]) * elem, bytes(rcnt[r]),
                      MPI_BYTE, r, tag, comm, &req.back());
            ++nmsg;
            nbytes += std::int64_t(rcnt[r]) * std::int64_t(elem);
          }
      for (int r = 0; r < nprocs; ++r)
        if (scnt[r] > 0)
          {
            req.emplace_back();
            MPI_Isend(static_cast<const char *>(sbuf) + std::size_t(sdisp[r]) * elem,
                      bytes(scnt[r]), MPI_BYTE, r, tag, comm, &req.back());
            ++nmsg;
            nbytes += std::int64_t(scnt[r]) * std::int64_t(elem);
          }
      if (!req.empty())
        MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
    }

    // ----------------------------------------------------------- groups
    void build_groups()
    {
      const auto &   cells = transport->local_cells();
      const std::int32_t n = transport->n_local();
      std::vector<hyperforest::Cell<SD>> s(n);
      for (std::int32_t t = 0; t < n; ++t)
        s[t] = spatial_cell<D, SD>(cells[t], index);
      std::vector<std::int32_t> order(n);
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [&](const std::int32_t a, const std::int32_t b) {
        return hyperforest::compare(s[a], s[b]) < 0;
      });
      leaf_group.assign(n, -1);
      group_cell_.clear();
      for (std::int32_t k = 0; k < n; ++k)
        {
          const std::int32_t t = order[k];
          if (group_cell_.empty() || group_cell_.back() != s[t])
            group_cell_.push_back(s[t]);
          leaf_group[t] = std::int32_t(group_cell_.size() - 1);
        }
      group_key_.assign(group_cell_.size(), std::numeric_limits<std::int64_t>::max());
      for (std::int32_t t = 0; t < n; ++t)
        {
          std::int64_t &k = group_key_[leaf_group[t]];
          k                = std::min(k, std::int64_t(transport->global_index(t)));
        }
      group_volume_.resize(group_cell_.size());
      for (std::size_t g = 0; g < group_cell_.size(); ++g)
        group_volume_[g] = volume(brick, brick.box(group_cell_[g]));

      std::int64_t mine = std::int64_t(group_cell_.size()), off = 0;
      MPI_Exscan(&mine, &off, 1, MPI_INT64_T, MPI_SUM, comm);
      group_offset_ = rank == 0 ? 0 : off;
      n_groups_global_ = 0;
      MPI_Allreduce(&mine, &n_groups_global_, 1, MPI_INT64_T, MPI_SUM, comm);

      fluid_volume_.resize(fluid->n_local());
      for (std::int32_t f = 0; f < fluid->n_local(); ++f)
        fluid_volume_[f] = volume(brick, brick.box(fluid->local_cell(f)));
      fluid_gfc0 = fluid->global_first_cell()[rank];

      stats_.transport_leaves = n;
      stats_.groups           = std::int64_t(group_cell_.size());
      stats_.fluid_leaves     = fluid->n_local();
    }

    // ------------------------------------------------------------- plan
    void build_plan()
    {
      const int G = n_groups();

      // 1. the fluid ranks that own a point of every group box
      std::vector<std::vector<std::int32_t>> q(nprocs);
      std::vector<std::int32_t>               self_q;
      for (int g = 0; g < G; ++g)
        {
          const auto &c  = group_cell_[g];
          const int   r0 = fluid->owner(c.first_descendant());
          const int   r1 = fluid->owner(c.last_descendant());
          if (r1 < r0)
            throw std::runtime_error("coupling: the fluid forest is not ordered along its curve");
          for (int r = r0; r <= r1; ++r)
            (r == rank ? self_q : q[r]).push_back(g);
        }

      std::vector<int> scnt(nprocs, 0), rcnt(nprocs, 0), sdisp, rdisp;
      for (int r = 0; r < nprocs; ++r)
        scnt[r] = int(q[r].size());
      MPI_Alltoall(scnt.data(), 1, MPI_INT, rcnt.data(), 1, MPI_INT, comm);
      ++stats_.setup_collectives;
      offsets(scnt, sdisp);
      offsets(rcnt, rdisp);
      std::vector<Query> sbuf(total(scnt, sdisp)), rbuf(total(rcnt, rdisp));
      for (int r = 0; r < nprocs; ++r)
        for (std::size_t k = 0; k < q[r].size(); ++k)
          {
            sbuf[sdisp[r] + k].s   = group_cell_[q[r][k]];
            sbuf[sdisp[r] + k].gid = group_offset_ + q[r][k];
            sbuf[sdisp[r] + k].key = group_key_[q[r][k]];
          }
      send_recv(sbuf.data(), scnt, sdisp, rbuf.data(), rcnt, rdisp, sizeof(Query), 101,
                stats_.setup_messages, stats_.setup_bytes);

      // 2. the local fluid leaves meeting every box
      std::vector<TPair>               t_pairs;
      std::vector<FPair>               f_pairs;
      std::vector<std::vector<Answer>> ans(nprocs);
      std::vector<std::int32_t>        hit;
      const auto answer = [&](const hyperforest::Cell<SD> &c, const std::int64_t gid,
                              const std::int64_t key, const int src) {
        overlapping_leaves<SD>(fluid->local_cells(), c, hit);
        for (const std::int32_t f : hit)
          {
            const auto  &L  = fluid->local_cell(f);
            const bool   in = L.contains(c);
            const double w  = in ? volume(brick, brick.box(c)) : volume(brick, brick.box(L));
            TreeOverlap  o;
            o.group  = gid;
            o.leaf   = fluid->global_index(f);
            o.volume = w;
            o.kind   = in ? Overlap::transport_in_fluid : Overlap::fluid_in_transport;
            o.trank  = src;
            o.frank  = rank;
            f_pairs.push_back(FPair{o, c, key});
            if (src == rank)
              t_pairs.push_back(TPair{o, L});
            else
              ans[src].push_back(Answer{L, gid, o.leaf, w, std::int32_t(in ? 0 : 1)});
          }
      };
      for (const std::int32_t g : self_q)
        answer(group_cell_[g], group_offset_ + g, group_key_[g], rank);
      for (int s = 0; s < nprocs; ++s)
        for (int k = 0; k < rcnt[s]; ++k)
          answer(rbuf[rdisp[s] + k].s, rbuf[rdisp[s] + k].gid, rbuf[rdisp[s] + k].key, s);

      // 3. the answers travel back to the ranks that asked
      std::vector<int> acnt(nprocs, 0), arcnt(nprocs, 0), adisp, ardisp;
      for (int r = 0; r < nprocs; ++r)
        acnt[r] = int(ans[r].size());
      MPI_Alltoall(acnt.data(), 1, MPI_INT, arcnt.data(), 1, MPI_INT, comm);
      ++stats_.setup_collectives;
      offsets(acnt, adisp);
      offsets(arcnt, ardisp);
      std::vector<Answer> asbuf(total(acnt, adisp)), arbuf(total(arcnt, ardisp));
      for (int r = 0; r < nprocs; ++r)
        for (std::size_t k = 0; k < ans[r].size(); ++k)
          asbuf[adisp[r] + k] = ans[r][k];
      send_recv(asbuf.data(), acnt, adisp, arbuf.data(), arcnt, ardisp, sizeof(Answer), 102,
                stats_.setup_messages, stats_.setup_bytes);
      for (int s = 0; s < nprocs; ++s)
        for (int k = 0; k < arcnt[s]; ++k)
          {
            const Answer &a = arbuf[ardisp[s] + k];
            TreeOverlap   o;
            o.group  = a.gid;
            o.leaf   = a.leaf_global;
            o.volume = a.volume;
            o.kind   = a.kind == 0 ? Overlap::transport_in_fluid : Overlap::fluid_in_transport;
            o.trank  = rank;
            o.frank  = s;
            t_pairs.push_back(TPair{o, a.leaf});
          }

      // 4. transport side: CSR by local group, sorted by fluid leaf
      std::sort(t_pairs.begin(), t_pairs.end(), [](const TPair &a, const TPair &b) {
        return a.o.group != b.o.group ? a.o.group < b.o.group : a.o.leaf < b.o.leaf;
      });
      t_ptr.assign(G + 1, 0);
      for (const auto &p : t_pairs)
        ++t_ptr[p.o.group - group_offset_ + 1];
      for (int g = 0; g < G; ++g)
        t_ptr[g + 1] += t_ptr[g];
      t_ov.resize(t_pairs.size());
      t_leaf.resize(t_pairs.size());
      t_omega.resize(t_pairs.size());
      for (std::size_t k = 0; k < t_pairs.size(); ++k)
        {
          t_ov[k]    = t_pairs[k].o;
          t_leaf[k]  = t_pairs[k].leaf;
          t_omega[k] = t_pairs[k].o.volume / group_volume_[t_pairs[k].o.group - group_offset_];
        }

      // 5. fluid side: CSR by local fluid leaf, sorted by group
      // canonical order: by fluid leaf, then by the smallest global transport
      // leaf of the group (unique, and the same for every partition)
      std::sort(f_pairs.begin(), f_pairs.end(), [](const FPair &a, const FPair &b) {
        return a.o.leaf != b.o.leaf ? a.o.leaf < b.o.leaf : a.key < b.key;
      });
      const std::int32_t nf = fluid->n_local();
      f_ptr.assign(nf + 1, 0);
      for (const auto &p : f_pairs)
        ++f_ptr[p.o.leaf - fluid_gfc0 + 1];
      for (std::int32_t f = 0; f < nf; ++f)
        f_ptr[f + 1] += f_ptr[f];
      f_ov.resize(f_pairs.size());
      f_group.resize(f_pairs.size());
      f_omega.resize(f_pairs.size());
      for (std::size_t k = 0; k < f_pairs.size(); ++k)
        {
          f_ov[k]    = f_pairs[k].o;
          f_group[k] = f_pairs[k].group;
          f_omega[k] = f_pairs[k].o.volume / fluid_volume_[f_pairs[k].o.leaf - fluid_gfc0];
        }

      // 6. what has to be sent and received
      //    material: the fluid leaf values the groups of this rank need
      {
        std::vector<Req> need, loc;
        for (const auto &p : t_pairs)
          (p.o.frank == rank ? loc : need).push_back(Req{p.o.frank, p.o.leaf});
        sort_unique(need);
        mat_recv = need;
        mat_recv_cnt = counts_of(mat_recv);
        offsets(mat_recv_cnt, mat_recv_disp);
        std::sort(loc.begin(), loc.end(),
                  [](const Req &a, const Req &b) { return a.id < b.id; });
        loc.erase(std::unique(loc.begin(), loc.end(),
                              [](const Req &a, const Req &b) { return a.id == b.id; }),
                  loc.end());
        mat_local.clear();
        for (const auto &r : loc)
          mat_local.push_back(r.id);
        t_slot.resize(t_pairs.size());
        for (std::size_t k = 0; k < t_pairs.size(); ++k)
          {
            const auto &o = t_pairs[k].o;
            if (o.frank == rank)
              {
                const auto it = std::lower_bound(mat_local.begin(), mat_local.end(), o.leaf);
                if (it == mat_local.end() || *it != o.leaf)
                  throw std::logic_error("coupling: internal error, local leaf not found");
                t_slot[k] = std::int32_t(mat_recv.size() + (it - mat_local.begin()));
              }
            else
              t_slot[k] = find_req(mat_recv, o.frank, o.leaf);
          }
      }
      //    radiation: the group sums the fluid leaves of this rank need
      {
        std::vector<Req> need;
        for (const auto &p : f_pairs)
          if (p.o.trank != rank)
            need.push_back(Req{p.o.trank, p.o.group});
        sort_unique(need);
        rad_recv = need;
        rad_recv_cnt = counts_of(rad_recv);
        offsets(rad_recv_cnt, rad_recv_disp);
        f_slot.resize(f_pairs.size());
        for (std::size_t k = 0; k < f_pairs.size(); ++k)
          {
            const auto &o = f_pairs[k].o;
            const std::int64_t g = o.group - group_offset_;
            if (o.trank == rank)
              {
                if (g < 0 || g >= G)
                  throw std::logic_error("coupling: internal error, local group not found");
                f_slot[k] = std::int32_t(rad_recv.size() + g);
              }
            else
              f_slot[k] = find_req(rad_recv, o.trank, o.group);
          }
      }
      //    material: the fluid leaf values this rank sends to the ranks
      //    whose groups need them
      {
        std::vector<Req> need;
        for (const auto &p : f_pairs)
          if (p.o.trank != rank)
            need.push_back(Req{p.o.trank, p.o.leaf});
        sort_unique(need);
        mat_send = need;
        mat_send_cnt = counts_of(mat_send);
        offsets(mat_send_cnt, mat_send_disp);
      }
      //    radiation: the group sums this rank sends to the ranks whose
      //    fluid leaves need them
      {
        std::vector<Req> need;
        for (const auto &p : t_pairs)
          if (p.o.frank != rank)
            need.push_back(Req{p.o.frank, p.o.group});
        sort_unique(need);
        rad_send = need;
        rad_send_cnt = counts_of(rad_send);
        offsets(rad_send_cnt, rad_send_disp);
      }

      stats_.overlaps       = std::int64_t(t_pairs.size());
      stats_.overlaps_fluid = std::int64_t(f_pairs.size());
      std::int64_t loc = 0;
      for (const auto &p : t_pairs)
        if (p.o.frank == rank)
          ++loc;
      stats_.overlaps_local = loc;
      double mc = 0;
      for (std::int32_t f = 0; f < nf; ++f)
        {
          double s = 0;
          for (std::int32_t k = f_ptr[f]; k < f_ptr[f + 1]; ++k)
            s += f_ov[k].volume;
          mc = std::max(mc, s / fluid_volume_[f]);
        }
      stats_.max_coverage = mc;
    }

    MPI_Comm comm   = MPI_COMM_NULL;
    int      rank   = 0, nprocs = 1;

    const hyperforest::Forest<SD> *   fluid     = nullptr;
    const hyperforest::Forest<D> *    transport = nullptr;
    hyperforest::ProductIndex         index;
    SpatialBrick<SD>                  brick;

    // transport side
    std::vector<hyperforest::Cell<SD>> group_cell_;   // distinct spatial boxes, Morton order
    std::vector<std::int32_t>          leaf_group;    // local transport leaf -> group
    std::vector<double>                group_volume_;
    std::vector<std::int64_t>          group_key_;
    std::int64_t                       group_offset_     = 0;
    std::int64_t                       n_groups_global_  = 0;
    std::vector<std::int32_t>          t_ptr, t_slot;
    std::vector<TreeOverlap>           t_ov;
    std::vector<hyperforest::Cell<SD>> t_leaf;
    std::vector<double>                t_omega;

    // fluid side
    std::int64_t                       fluid_gfc0 = 0;
    std::vector<double>                fluid_volume_;
    std::vector<std::int32_t>          f_ptr, f_slot;
    std::vector<TreeOverlap>           f_ov;
    std::vector<hyperforest::Cell<SD>> f_group;
    std::vector<double>                f_omega;

    // requests
    std::vector<Req>         mat_send, mat_recv, rad_send, rad_recv;
    std::vector<std::int64_t> mat_local;
    std::vector<int>         mat_send_cnt, mat_send_disp, mat_recv_cnt, mat_recv_disp;
    std::vector<int>         rad_send_cnt, rad_send_disp, rad_recv_cnt, rad_recv_disp;

    Stats stats_;
  };
} // namespace coupling

#endif
