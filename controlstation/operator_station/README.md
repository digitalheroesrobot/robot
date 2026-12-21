# Standalone Operator Station

This application is separate from the existing Control Station.

## Launch

From the workspace:

```bash
cd ~/openarmx_ws/controlstation
bash operator_station/run_operator_hmi.sh
```

## One-time CAN helper installation

The startup application configures CAN interfaces can1, can0, and can2 through a restricted root-owned helper. Install it once:

```bash
sudo bash ~/openarmx_ws/controlstation/operator_station/scripts/install_can_helper.sh
```

## Robot mapping

- Robot 1: can1
- Robot 2: can0
- Robot 3: can2

Each robot uses arm motor IDs 1-7. Motor ID 8 is excluded. Robot initialization runs sequentially; motor feedback is checked before the five-second smooth zero calibration. A failure stops startup and keeps the HMI closed. Detailed diagnostics are written to the launching terminal; the splash only reports the failed robot or startup stage.

The existing Control Station and its launchers are not modified.
