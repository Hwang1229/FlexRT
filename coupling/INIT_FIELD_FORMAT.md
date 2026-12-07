# Initial field file format for the coupled driver  (v1)

The driver key `init=<file>` replaces the hard-coded hot blob. Two layouts are
accepted. `#` starts a comment. All numbers are free-format.

## Layout A: 2D regular grid

    radhydro-init v1
    units <code|physical>
    grid 2d
    nr <int>  nz <int>
    r0 <double>  r1 <double>
    z0 <double>  z1 <double>
    <nr*nz data lines, each: rho T>

Data order: z outer, r inner — for j in 0..nz-1, for i in 0..nr-1.
Cell (i,j) covers r in [r0 + i*hr, r0 + (i+1)*hr], hr = (r1-r0)/nr, likewise z.
The driver samples the field at the cell centre of the fluid mesh (bilinear in
r and z, clamped at the border). r0 = 0 is the axis.

## Layout B: 1D profile along z, extended in r

    radhydro-init v1
    units <code|physical>
    profile z
    nz <int>  z0 <double>  z1 <double>
    <nz data lines, each: rho T>
    radial <uniform|exponential|selfsimilar>  r_scale <double>

* uniform      — the profile is used for every r.
* exponential  — rho(r,z) = rho(z) * exp(-r / r_scale); T(r,z) = T(z).
* selfsimilar  — isothermal self-similar expansion (Mora): the profile is
                 scaled radially by (1 + (r/r_scale)^2)^(-3/2) for rho and by
                 (1 + (r/r_scale)^2)^(-1) for T. Documented as an ESTIMATE.

## Units

`units=physical` means rho in g/cm^3, T in eV, r and z in cm; the driver
converts with the active preset (`units=<preset>`, see coupling/units/).
`units=code` means the numbers are already in code units.

## Invariants the driver must keep

* `init=` is ignored when it is absent: the hot-blob initial condition and every
  number of the verified baseline stay bitwise identical.
* The initial velocity is zero; the fluid EOS maps (rho, T) to the conserved
  state as it does for the hot blob.
