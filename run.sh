#!/usr/bin/env bash

cd ~/openarmx_ws || exit 1

sudo bash ~/openarmx_ws/controlstation/scripts/install_can_helper.sh
if [ $? -ne 0 ]; then
    echo "CAN 관리자 설정에 실패했습니다."
    exit 1
fi

cd ~/openarmx_ws/controlstation || exit 1
python3 main.py