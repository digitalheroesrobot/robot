#!/usr/bin/env bash

cd ~/openarmx_ws || exit 1

sudo bash ~/openarmx_ws/controlstation/scripts/install_can_helper.sh
if [ $? -ne 0 ]; then
    echo "Failed to configure the CAN manager."
    exit 1
fi

cd ~/openarmx_ws/controlstation || exit 1
python3 main.py