// Tests of the parallel exchange: (c) the result does not depend on the
// partition, (d) the extensive quantities are conserved, (e) the number of
// messages and the size of the buffers as a function of np.
//
// Run mpirun -np 1 ./test_exchange first: it writes the radiation values of
// every fluid leaf to coupling_ref_<case>.bin, which the runs with np = 2, 3
// compare their own leaves with (the material values are compared bitwise
// through the checksums instead).
#include "test_common.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace coupling;
using namespace test;

#define CHECK(cond, msg)                                                             \
  do                                                                                 \
    {                                                                                \
      if (!(cond))                                                                   \
        {                                                                            \
          ++n_failed;                                                                \
          if (n_failed < 20)                                                         \
            std::printf("FAILED (rank %d): %s [%s]\n", rank, msg, #cond);            \
        }                                                                            \
    }                                                                                \
  while (0)

// Reference of the np = 1 run: the radiation values of every fluid leaf, by
// global index.
struct RefRecord
{
  std::int64_t id;
  double       v[4];
};

static std::string ref_path(const char *name)
{
  std::string s = "coupling_ref_";
  for (; *name != 0; ++name)
    s += std::isalnum(static_cast<unsigned char>(*name)) ? *name : '_';
  return s + ".bin";
}

static void write_ref(const char *name, const std::vector<RefRecord> &r)
{
  std::FILE *f = std::fopen(ref_path(name).c_str(), "wb");
  if (f == nullptr)
    return;
  const std::int64_t n = std::int64_t(r.size());
  std::fwrite(&n, sizeof(n), 1, f);
  if (n > 0)
    std::fwrite(r.data(), sizeof(RefRecord), std::size_t(n), f);
  std::fclose(f);
}

static bool read_ref(const char *name, std::vector<RefRecord> &r)
{
  std::FILE *f = std::fopen(ref_path(name).c_str(), "rb");
  if (f == nullptr)
    return false;
  std::int64_t n = 0;
  if (std::fread(&n, sizeof(n), 1, f) != 1)
    {
      std::fclose(f);
      return false;
    }
  r.resize(std::size_t(n));
  if (n > 0 && std::fread(r.data(), sizeof(RefRecord), std::size_t(n), f) != std::size_t(n))
    {
      std::fclose(f);
      return false;
    }
  std::fclose(f);
  return true;
}

static double sum_global(double v)
{
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return v;
}
static std::int64_t stat_sum(const std::int64_t v)
{
  std::int64_t s = v;
  MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  return s;
}
static std::int64_t stat_max(const std::int64_t v)
{
  std::int64_t s = v;
  MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
  return s;
}
static double stat_max(const double v)
{
  double s = v;
  MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return s;
}

template <int D, int SD>
static void run_case(const char *name, const SpatialBrick<SD> &brick,
                     const std::array<int, D - SD> &n_ang,
                     const std::array<bool, D - SD> &periodic, const int lf, const int lt,
                     const int rf, const int rt, const int pct, const bool balance,
                     const int mode)
{
  const bool     coherent = mode != 0;
  Problem<D, SD> p(brick, n_ang, periodic, lf, lt, rf, rt, pct, balance, mode);
  Exchange<D, SD> ex(*p.fluid, *p.transport, p.index, brick);
  const std::int32_t nf = p.fluid->n_local(), nt = p.transport->n_local();

  // ------------------------------------------------- fluid -> transport
  std::vector<MaterialCell> fin(nf), tout;
  double                    Ef = 0; // sum over the fluid leaves of vol * rho
  for (std::int32_t f = 0; f < nf; ++f)
    {
      const std::uint64_t id = std::uint64_t(p.fluid->global_index(f));
      fin[f] = MaterialCell{rnd(id, 1), rnd(id, 2), rnd(id, 3), rnd(id, 4)};
      Ef += volume(brick, brick.box(p.fluid->local_cell(f))) * fin[f].rho;
    }
  ex.exchange_material(fin, tout);

  // every leaf of a group carries the same value
  const auto   first    = first_leaf_of_group<D, SD>(ex, nt);
  std::int64_t bad_same = 0;
  for (std::int32_t t = 0; t < nt; ++t)
    {
      const auto &a = tout[t], &b = tout[first[ex.group_of_leaf(t)]];
      if (a.rho != b.rho || a.T != b.T || a.cv != b.cv || a.Z != b.Z)
        ++bad_same;
    }
  // the extensive total: the sum over the groups of vol * rho equals the sum
  // over the pairs of (measure of the intersection) * (value of the fluid
  // leaf); it is the fluid total when every fluid leaf is covered once
  double      mat_lhs = 0, mat_rhs = 0;
  const auto &fp  = ex.fluid_overlaps();
  const auto &fpt = ex.fluid_overlap_ptr();
  for (int g = 0; g < ex.n_groups(); ++g)
    mat_lhs += ex.group_volume(g) * tout[first[g]].rho;
  for (std::int32_t f = 0; f < nf; ++f)
    for (std::int32_t k = fpt[f]; k < fpt[f + 1]; ++k)
      mat_rhs += fp[k].volume * fin[f].rho;
  mat_lhs = sum_global(mat_lhs);
  mat_rhs = sum_global(mat_rhs);
  Ef      = sum_global(Ef);
  const double cons_mat = std::abs(mat_lhs - mat_rhs) / std::max(std::abs(mat_lhs), std::abs(mat_rhs));
  const bool   single_cover = std::abs(stat_max(ex.stats().max_coverage) - 1.0) < 1e-12;
  const double cons_mat_phys =
    single_cover ? std::abs(mat_lhs - Ef) / std::max(std::abs(mat_lhs), std::abs(Ef)) : 0.0;

  std::uint64_t cs_mat = 0;
  for (std::int32_t t = 0; t < nt; ++t)
    {
      const double v[4] = {tout[t].rho, tout[t].T, tout[t].cv, tout[t].Z};
      cs_mat += value_hash(std::uint64_t(p.transport->global_index(t)), v, 4);
    }
  MPI_Allreduce(MPI_IN_PLACE, &cs_mat, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);

  // ------------------------------------------------- transport -> fluid
  std::vector<RadiationCell> tin(nt), fout;
  double                     Et = 0;
  for (std::int32_t t = 0; t < nt; ++t)
    {
      const std::uint64_t id = std::uint64_t(p.transport->global_index(t));
      tin[t] = RadiationCell{rnd(id, 5), rnd(id, 6), {{rnd(id, 7), rnd(id, 8)}}};
      Et += ex.group_volume(ex.group_of_leaf(t)) * tin[t].q;
    }
  ex.exchange_radiation(tin, fout);
  double Ef2 = 0;
  for (std::int32_t f = 0; f < nf; ++f)
    Ef2 += volume(brick, brick.box(p.fluid->local_cell(f))) * fout[f].q;
  Ef2           = sum_global(Ef2);
  Et            = sum_global(Et);
  const double cons_rad = std::abs(Ef2 - Et) / std::max(std::abs(Ef2), std::abs(Et));

  std::uint64_t cs_rad = 0;
  for (std::int32_t f = 0; f < nf; ++f)
    {
      const double v[4] = {fout[f].q, fout[f].energy_density, fout[f].flux[0], fout[f].flux[1]};
      cs_rad += value_hash(std::uint64_t(p.fluid->global_index(f)), v, 4);
    }
  MPI_Allreduce(MPI_IN_PLACE, &cs_rad, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);

  // ------------------------------------- (c) partition independence
  double ref_diff = -1.0; // -1: no reference to compare with
  if (np == 1)
    {
      std::vector<RefRecord> r(nf);
      for (std::int32_t f = 0; f < nf; ++f)
        {
          r[f].id   = std::int64_t(p.fluid->global_index(f));
          r[f].v[0] = fout[f].q;
          r[f].v[1] = fout[f].energy_density;
          r[f].v[2] = fout[f].flux[0];
          r[f].v[3] = fout[f].flux[1];
        }
      if (rank == 0)
        write_ref(name, r);
    }
  else
    {
      std::vector<RefRecord> r;
      if (read_ref(name, r))
        {
          std::sort(r.begin(), r.end(),
                    [](const RefRecord &a, const RefRecord &b) { return a.id < b.id; });
          double d = 0;
          for (std::int32_t f = 0; f < nf; ++f)
            {
              const std::int64_t id = std::int64_t(p.fluid->global_index(f));
              const auto         it = std::lower_bound(
                r.begin(), r.end(), id,
                [](const RefRecord &a, const std::int64_t b) { return a.id < b; });
              if (it == r.end() || it->id != id)
                continue;
              const double got[4] = {fout[f].q, fout[f].energy_density, fout[f].flux[0],
                                     fout[f].flux[1]};
              for (int k = 0; k < 4; ++k)
                d = std::max(d, std::abs(got[k] - it->v[k]) / std::max(1.0, std::abs(it->v[k])));
            }
          ref_diff = d;
        }
    }
  if (ref_diff >= 0)
    ref_diff = stat_max(ref_diff);

  // the rounding error of a sum of n terms grows like sqrt(n) eps
  const double tol = 1e-15 * std::sqrt(double(stat_sum(nt)));

  CHECK(bad_same == 0, "the leaves of a group do not carry the same material");
  CHECK(cons_mat < tol, "fluid -> transport is not conservative");
  CHECK(cons_mat_phys < tol, "fluid -> transport does not conserve the fluid total");
  CHECK(cons_rad < tol, "transport -> fluid is not conservative");
  if (ref_diff >= 0)
    CHECK(ref_diff < 1e-12, "the radiation values depend on the partition");

  // ------------------------------------------------------------- (e)
  const auto &st = ex.stats();
  const std::int64_t msgs = stat_sum(st.setup_messages) + stat_sum(st.material_messages) +
                            stat_sum(st.radiation_messages);
  if (np == 1)
    CHECK(msgs == 0, "np = 1 must not send any message");

  // every reduction is collective: all of them before the printing
  const std::int64_t s_nf = stat_sum(nf), s_nt = stat_sum(nt);
  const std::int64_t s_groups = stat_sum(st.groups), s_pairs = stat_sum(st.overlaps);
  const std::int64_t s_local = stat_sum(st.overlaps_local);
  const double       s_cov   = stat_max(st.max_coverage);
  const std::int64_t m_setup = stat_sum(st.setup_messages);
  const std::int64_t m_mat   = stat_sum(st.material_messages);
  const std::int64_t m_rad   = stat_sum(st.radiation_messages);
  const std::int64_t b_setup = stat_sum(st.setup_bytes);
  const std::int64_t b_mat   = stat_sum(st.material_bytes);
  const std::int64_t b_rad   = stat_sum(st.radiation_bytes);
  const std::int64_t x_setup = stat_max(st.setup_bytes);
  const std::int64_t x_mat   = stat_max(st.material_bytes);
  const std::int64_t x_rad   = stat_max(st.radiation_bytes);

  if (rank == 0)
    std::printf("%-30s D=%d %s, np=%d\n"
                "    fluid leaves %lld, transport leaves %lld, groups %lld, pairs %lld "
                "(local %lld), max coverage %.4f\n"
                "    conservation: material %.3e (fluid total %.3e), radiation %.3e "
                "(tolerance %.1e)\n"
                "    radiation vs the np=1 reference: %.3e\n"
                "    messages (sum over ranks): setup %lld, material %lld, radiation %lld\n"
                "    bytes    (sum over ranks): setup %lld, material %lld, radiation %lld\n"
                "    largest buffer of a rank: setup %lld B, material %lld B, radiation %lld B\n"
                "    CHECKSUM %s material %016llx\n"
                "    CHECKSUM %s radiation %016llx\n",
                name, D, coherent ? "coherent" : "overlapping boxes", np, (long long)s_nf,
                (long long)s_nt, (long long)s_groups, (long long)s_pairs, (long long)s_local,
                s_cov, cons_mat, cons_mat_phys, cons_rad, tol, ref_diff, (long long)m_setup,
                (long long)m_mat, (long long)m_rad, (long long)b_setup, (long long)b_mat,
                (long long)b_rad, (long long)x_setup, (long long)x_mat, (long long)x_rad, name,
                (unsigned long long)cs_mat, name, (unsigned long long)cs_rad);
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  Brick b;
  b.trees        = {{2, 1}};
  b.lo           = {{0.0, 0.0}};
  b.hi           = {{1.0, 1.0}};
  b.axisymmetric = true;
  const SpatialBrick<2> axisym = spatial_brick(b);

  b.trees = {{2, 2}};
  const SpatialBrick<2> axisym4 = spatial_brick(b);

  run_case<4, 2>("axisym 2x1, fluid fine", axisym, {{2, 2}}, {{true, true}}, 3, 1, 2, 1, 30, false,
                 1);
  run_case<4, 2>("axisym 2x1, focus", axisym, {{2, 2}}, {{true, true}}, 1, 1, 4, 4, 30, false, 2);
  run_case<4, 2>("axisym 2x2, transport fine", axisym4, {{2, 1}}, {{true, false}}, 1, 2, 1, 3, 35,
                 false, 1);
  run_case<4, 2>("axisym 2x2, directions apart", axisym4, {{2, 2}}, {{true, true}}, 2, 2, 2, 3, 35,
                 false, 0);

  if (rank == 0)
    std::printf("test_exchange: np=%d, %d failure(s)\n", np, n_failed);
  int failed = n_failed;
  MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  return failed == 0 ? 0 : 1;
}
