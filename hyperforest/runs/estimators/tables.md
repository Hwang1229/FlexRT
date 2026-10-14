
### searchlight near 1M dofs

| run | qoi @1M | phi_fine @1M | I @1M | time @1M | dwr_sumabs @1M |
|---|---|---|---|---|---|
| jump | 3.58e-03 (1.1M) | 1.41e-02 (1.1M) | 4.28e-02 (1.1M) | 2.1 (1.1M) | 5.38e-02 (1.1M) |
| residual | 3.08e-03 (1.1M) | 9.33e-03 (1.1M) | 3.64e-02 (1.1M) | 2.3 (1.1M) | 4.54e-02 (1.1M) |
| DWR, local z~ | 2.57e-03 (1.1M) | 2.15e-02 (1.1M) | 7.61e-02 (1.1M) | 2.1 (1.1M) | 3.31e-02 (1.1M) |
| DWR, global z~ | 1.11e-03 (1.1M) | 2.96e-02 (1.1M) | 8.65e-02 (1.1M) | 6.3 (1.1M) | 3.49e-02 (1.1M) |
| h, px=2 ps=1, jump | 2.27e-03 (1.2M) | 3.61e-03 (1.2M) | 3.14e-02 (1.2M) | 3.1 (1.2M) | 5.68e-03 (1.2M) |
| hp modal, jump | 3.91e-03 (1.0M) | 1.39e-02 (1.0M) | 4.87e-02 (1.0M) | 3.6 (1.0M) | 5.55e-02 (1.0M) |
| hp enrich, jump | 7.65e-04 (1.2M) | 4.22e-03 (1.2M) | 1.45e-02 (1.2M) | 5.4 (1.2M) | 6.91e-03 (1.2M) |
| hp modal, DWR | 3.51e-03 (1.1M) | 2.61e-02 (1.1M) | 1.06e-01 (1.1M) | 18.4 (1.1M) | 4.15e-02 (1.1M) |
| hp enrich-goal, DWR | 9.21e-05 (1.4M) | 8.86e-03 (1.4M) | 6.37e-02 (1.4M) | 19.0 (1.4M) | 2.96e-03 (1.4M) |

### box source near 1M dofs

| run | qoi @1M | grid @1M | far @1M | circle @1M | tv @1M | time @1M | dwr_sumabs @1M |
|---|---|---|---|---|---|---|---|
| jump | 6.12e-03 (1.1M) | 4.55e-02 (1.1M) | 1.90e-02 (1.1M) | 2.26e-02 (1.1M) | 2.72 (1.1M) | 2.4 (1.1M) | 2.67e-01 (1.1M) |
| residual | 4.72e-02 (1.0M) | 4.90e-02 (1.0M) | 2.76e-02 (1.0M) | 5.54e-02 (1.0M) | 7.86 (1.0M) | 2.9 (1.0M) | 2.52e-01 (1.0M) |
| DWR, local z~ | 7.16e-03 (1.3M) | 2.13e-01 (1.3M) | 3.43e-01 (1.3M) | 1.84e-01 (1.3M) | 9.20 (1.3M) | 2.8 (1.3M) | 7.11e-02 (1.3M) |
| DWR, global z~ | 3.03e-04 (1.3M) | 2.28e-01 (1.3M) | 3.69e-01 (1.3M) | 2.05e-01 (1.3M) | 10.06 (1.3M) | 4.7 (1.3M) | 8.86e-02 (1.3M) |
| h, px=2 ps=1, jump | 2.92e-03 (1.1M) | 6.30e-02 (1.1M) | 1.65e-02 (1.1M) | 1.45e-02 (1.1M) | 2.22 (1.1M) | 3.6 (1.1M) | 1.14e-01 (1.1M) |
| hp modal, jump | 1.94e-03 (1.1M) | 3.95e-02 (1.1M) | 1.61e-02 (1.1M) | 1.28e-02 (1.1M) | 2.20 (1.1M) | 5.7 (1.1M) | 2.01e-01 (1.1M) |
| hp enrich, jump | 2.88e-03 (1.3M) | 5.43e-02 (1.3M) | 1.14e-02 (1.3M) | 8.85e-03 (1.3M) | 1.62 (1.3M) | 7.6 (1.3M) | 1.23e-01 (1.3M) |
| hp modal, DWR | 1.68e-03 (1.1M) | 2.26e-01 (1.1M) | 3.63e-01 (1.1M) | 1.96e-01 (1.1M) | 9.15 (1.1M) | 9.5 (1.1M) | 6.27e-02 (1.1M) |
| hp enrich-goal, DWR | 1.16e-03 (1.2M) | 2.29e-01 (1.2M) | 3.56e-01 (1.2M) | 1.91e-01 (1.2M) | 8.63 (1.2M) | 8.9 (1.2M) | 3.48e-02 (1.2M) |
| jump [ring J] | 2.78e-03 (1.1M) | 4.55e-02 (1.1M) | 1.90e-02 (1.1M) | 2.26e-02 (1.1M) | 2.72 (1.1M) | 2.7 (1.1M) | 2.21e-02 (1.1M) |
| DWR (ring), global z~ [ring J] | 3.09e-03 (1.0M) | 8.59e-02 (1.0M) | 5.28e-02 (1.0M) | 5.10e-02 (1.0M) | 5.08 (1.0M) | 3.3 (1.0M) | 1.21e-02 (1.0M) |

### searchlight near 2.5M dofs

| run | qoi @2.5M | phi_fine @2.5M | I @2.5M | time @2.5M | dwr_sumabs @2.5M |
|---|---|---|---|---|---|
| jump | 1.15e-03 (2.2M) | 8.83e-03 (2.2M) | 2.51e-02 (2.2M) | 4.0 (2.2M) | 3.47e-02 (2.2M) |
| residual | 5.12e-04 (2.3M) | 6.92e-03 (2.3M) | 2.27e-02 (2.3M) | 4.5 (2.3M) | 2.81e-02 (2.3M) |
| DWR, local z~ | 3.31e-04 (2.2M) | 1.96e-02 (2.2M) | 7.10e-02 (2.2M) | 4.2 (2.2M) | 2.16e-02 (2.2M) |
| DWR, global z~ | 7.29e-04 (2.2M) | 2.43e-02 (2.2M) | 7.76e-02 (2.2M) | 13.4 (2.2M) | 2.22e-02 (2.2M) |
| h, px=2 ps=1, jump | 8.93e-04 (2.5M) | 2.61e-03 (2.5M) | 2.53e-02 (2.5M) | 6.3 (2.5M) | 3.16e-03 (2.5M) |
| hp modal, jump | 3.84e-03 (2.4M) | 8.70e-03 (2.4M) | 4.40e-02 (2.4M) | 9.8 (2.4M) | 3.21e-02 (2.4M) |
| hp enrich, jump | 3.95e-05 (2.3M) | 2.58e-03 (2.3M) | 6.24e-03 (2.3M) | 11.6 (2.3M) | 3.77e-03 (2.3M) |
| hp modal, DWR | 1.28e-03 (2.5M) | 2.25e-02 (2.5M) | 1.07e-01 (2.5M) | 61.6 (2.5M) | 3.03e-02 (2.5M) |
| hp enrich-goal, DWR | 1.71e-04 (3.0M) | 8.02e-03 (3.0M) | 5.98e-02 (3.0M) | 47.8 (3.0M) | 1.31e-03 (3.0M) |

### box source near 2.5M dofs

| run | qoi @2.5M | grid @2.5M | far @2.5M | circle @2.5M | tv @2.5M | time @2.5M | dwr_sumabs @2.5M |
|---|---|---|---|---|---|---|---|
| jump | 6.92e-03 (2.2M) | 3.86e-02 (2.2M) | 1.64e-02 (2.2M) | 1.03e-02 (2.2M) | 1.75 (2.2M) | 4.1 (2.2M) | 1.98e-01 (2.2M) |
| residual | 4.42e-03 (2.1M) | 3.01e-02 (2.1M) | 1.71e-02 (2.1M) | 1.10e-02 (2.1M) | 1.78 (2.1M) | 4.9 (2.1M) | 1.86e-01 (2.1M) |
| DWR, local z~ | 1.69e-03 (2.6M) | 2.11e-01 (2.6M) | 3.38e-01 (2.6M) | 1.79e-01 (2.6M) | 8.76 (2.6M) | 5.3 (2.6M) | 4.64e-02 (2.6M) |
| DWR, global z~ | 4.90e-04 (2.8M) | 2.27e-01 (2.8M) | 3.67e-01 (2.8M) | 2.04e-01 (2.8M) | 9.89 (2.8M) | 9.2 (2.8M) | 5.11e-02 (2.8M) |
| h, px=2 ps=1, jump | 2.28e-03 (2.2M) | 4.29e-02 (2.2M) | 1.07e-02 (2.2M) | 1.29e-02 (2.2M) | 2.09 (2.2M) | 6.4 (2.2M) | 7.06e-02 (2.2M) |
| hp modal, jump | 2.46e-03 (2.5M) | 3.57e-02 (2.5M) | 1.99e-02 (2.5M) | 1.62e-02 (2.5M) | 4.07 (2.5M) | 11.2 (2.5M) | 1.78e-01 (2.5M) |
| hp enrich, jump | 2.32e-03 (2.6M) | 4.12e-02 (2.6M) | 1.38e-02 (2.6M) | 1.57e-02 (2.6M) | 2.51 (2.6M) | 13.7 (2.6M) | 8.13e-02 (2.6M) |
| hp modal, DWR | 8.23e-04 (2.8M) | 2.05e-01 (2.8M) | 3.29e-01 (2.8M) | 1.76e-01 (2.8M) | 8.17 (2.8M) | 21.7 (2.8M) | 3.08e-02 (2.8M) |
| hp enrich-goal, DWR | 1.78e-03 (2.4M) | 2.26e-01 (2.4M) | 3.49e-01 (2.4M) | 1.97e-01 (2.4M) | 8.71 (2.4M) | 20.9 (2.4M) | 1.44e-02 (2.4M) |
| jump [ring J] | 5.57e-04 (2.2M) | 3.86e-02 (2.2M) | 1.64e-02 (2.2M) | 1.03e-02 (2.2M) | 1.75 (2.2M) | 4.6 (2.2M) | 1.39e-02 (2.2M) |
| DWR (ring), global z~ [ring J] | 1.62e-04 (2.1M) | 4.26e-02 (2.1M) | 1.96e-02 (2.1M) | 2.31e-02 (2.1M) | 4.22 (2.1M) | 6.0 (2.1M) | 8.31e-03 (2.1M) |

### Cost of the whole run (wall time [s], 8 ranks): total, goal estimation (adjoint, enriched adjoint, indicators; diagnostics unless DWR marks), enrichment prediction; peak memory [MB]

| case | run | last dofs | total | goal | prediction | total - goal (diag. runs) | peak RSS |
|---|---|---|---|---|---|---|---|
| sl | jump | 4.42M | 13.6 | 11.4 | 0.0 | 2.2 | 2970 |
| sl | residual | 4.65M | 15.9 | 13.3 | 0.0 | 2.6 | 2906 |
| sl | DWR, local z~ | 4.42M | 15.0 | 12.6 | 0.0 | 15.0 | 3701 |
| sl | DWR, global z~ | 4.56M | 56.1 | 53.7 | 0.0 | 56.1 | 3711 |
| sl | h, px=2 ps=1, jump | 2.47M | 11.7 | 10.2 | 0.0 | 1.5 | 2750 |
| sl | hp modal, jump | 3.50M | 23.4 | 19.3 | 0.0 | 4.1 | 3170 |
| sl | hp enrich, jump | 4.87M | 43.5 | 37.0 | 2.0 | 6.6 | 5533 |
| sl | hp modal, DWR | 4.82M | 190.2 | 180.5 | 0.0 | 190.2 | 4411 |
| sl | hp enrich-goal, DWR | 2.96M | 108.3 | 103.8 | 1.7 | 108.3 | 4265 |
| src | jump | 4.40M | 13.2 | 10.4 | 0.0 | 2.7 | 3283 |
| src | residual | 4.33M | 15.0 | 11.7 | 0.0 | 3.3 | 3377 |
| src | DWR, local z~ | 2.63M | 9.5 | 7.2 | 0.0 | 9.5 | 2357 |
| src | DWR, global z~ | 2.82M | 17.6 | 15.5 | 0.0 | 17.6 | 2784 |
| src | h, px=2 ps=1, jump | 4.57M | 20.8 | 17.2 | 0.0 | 3.6 | 3934 |
| src | hp modal, jump | 3.68M | 21.9 | 16.3 | 0.0 | 5.6 | 3000 |
| src | hp enrich, jump | 2.63M | 23.2 | 18.3 | 1.2 | 4.9 | 3446 |
| src | hp modal, DWR | 4.02M | 49.3 | 43.0 | 0.0 | 49.3 | 3268 |
| src | hp enrich-goal, DWR | 5.25M | 82.5 | 74.1 | 2.5 | 82.5 | 5293 |
| src | jump [ring J] | 4.40M | 14.7 | 11.7 | 0.0 | 3.0 | 3070 |
| src | DWR (ring), global z~ [ring J] | 4.27M | 18.3 | 15.3 | 0.0 | 18.3 | 3230 |

### sl: effectivity indices by cycle (dofs: jump/||e||, residual/||e||, DWR local, DWR global)

      16384 jump 0.99 res 0.89  | DWR local +0.30 (J err +3.60e-03)  | DWR global +0.61 (J err +3.60e-03)
      32704 jump 1.44 res 1.07  | DWR local +0.82 (J err +1.74e-03)  | DWR global +0.83 (J err +1.74e-03)
      64144 jump 1.61 res 1.04  | DWR local +1.22 (J err +3.17e-04)  | DWR global +0.97 (J err +4.56e-04)
     128944 jump 2.06 res 1.01  | DWR local +0.56 (J err -1.90e-04)  | DWR global -0.16 (J err +3.73e-05)
     262384 jump 1.99 res 1.09  | DWR local +1.30 (J err -5.19e-05)  | DWR global +1.08 (J err -9.31e-05)
     538144 jump 1.72 res 1.06  | DWR local +1.64 (J err -1.80e-05)  | DWR global +1.15 (J err -1.08e-05)
    1082944 jump 1.81 res 1.05  | DWR local +0.61 (J err +2.77e-05)  | DWR global +1.12 (J err +1.20e-05)
    2184064 jump 1.97 res 1.15  | DWR local +1.65 (J err -3.57e-06)  | DWR global +0.98 (J err -7.86e-06)
    4421584 jump 1.74 res 1.09  | DWR local +0.69 (J err +2.02e-06)  | DWR global +0.97 (J err +3.83e-06)

### src: effectivity indices by cycle (dofs: jump/||e||, residual/||e||, DWR local, DWR global)

      16384 jump 1.27 res 1.88  | DWR local +0.13 (J err -5.87e-05)  | DWR global +8.04 (J err -5.87e-05)
      31744 jump 1.34 res 1.67  | DWR local -1.96 (J err +6.37e-05)  | DWR global -2.70 (J err +6.38e-05)
      62464 jump 1.35 res 1.46  | DWR local +0.70 (J err +6.32e-04)  | DWR global +1.12 (J err +4.92e-04)
     123904 jump 1.40 res 1.34  | DWR local +1.86 (J err -3.67e-05)  | DWR global +1.45 (J err +1.22e-04)
     250624 jump 1.47 res 1.25  | DWR local -1.11 (J err +8.23e-06)  | DWR global +0.74 (J err +7.10e-05)
     511744 jump 1.55 res 1.01  | DWR local -0.06 (J err +1.54e-05)  | DWR global -0.23 (J err +6.11e-06)
    1058944 jump 1.78 res 0.97  | DWR local +0.30 (J err +2.76e-05)  | DWR global +3.46 (J err +1.17e-06)
    2184304 jump 1.67 res 0.91  | DWR local +0.43 (J err +6.53e-06)  | DWR global +0.93 (J err +1.89e-06)

### Per element: Spearman rho with ||I - u_h||^2_K / share of the error marked (top N/15, relative to oracle marking); jump marking (diag/)

| case | cycle | elements | region | eta_jump | eta_res | abs(eta_dwr) |
|---|---|---|---|---|---|---|
| sl | 4 | 16399 | all | +0.81 / 0.79 | +0.87 / 0.67 | +0.53 / 0.57 |
| sl | 5 | 33634 | all | +0.80 / 0.74 | +0.84 / 0.73 | +0.42 / 0.55 |
| sl | 6 | 67684 | all | +0.63 / 0.86 | +0.56 / 0.84 | +0.22 / 0.44 |
| src | 4 | 15664 | all | +0.67 / 0.69 | +0.86 / 0.57 | +0.02 / 0.26 |
| src | 4 | 7136 | far r > 0.2 | +0.80 / 0.72 | +0.94 / 0.84 | +0.01 / 0.27 |
| src | 5 | 31984 | all | +0.56 / 0.74 | +0.67 / 0.90 | -0.01 / 0.17 |
| src | 5 | 14912 | far r > 0.2 | +0.70 / 0.76 | +0.68 / 0.94 | -0.01 / 0.14 |
| src | 6 | 66184 | all | +0.61 / 0.72 | +0.81 / 0.62 | -0.02 / 0.17 |
| src | 6 | 33320 | far r > 0.2 | +0.76 / 0.82 | +0.75 / 0.69 | -0.05 / 0.14 |

### Box source, 256^2 grid, far field r > 0.2: Spearman rho of the indicator densities with |phi_h - phi|^2 (diag/, jump marking)

| cycle | eta_x | eta_ang_jump | eta_res | eta_dwr |
|---|---|---|---|---|
| 4 | +0.79 | +0.74 | +0.37 | +0.19 |
| 5 | +0.63 | +0.38 | +0.37 | +0.17 |
| 6 | +0.35 | -0.27 | +0.13 | +0.11 |
