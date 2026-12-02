"""Lightweight runtime language support for the Control Station."""

import weakref
from PySide6.QtCore import QSettings

_LANGUAGE = "zh"
_WIDGETS = []
_SETTINGS = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")

ZH = {
"OPENARMX ROBOT CONTROL STATION":"OPENARMX 机器人控制站",
"ROBOT CONTROL STATION":"机器人控制站","SYSTEM STANDBY":"系统待机","LANGUAGE":"语言",
"01  DEVICE CONNECTION":"01  设备连接","02  ROBOT CONTROL":"02  机器人控制","03  PARAMETERS":"03  参数设置",
"DEVICE CONNECTION":"设备连接","DUAL PEAK PCAN-USB FD  /  CLASSIC CAN 1 Mbps  /  CAN0 RIGHT · CAN1 LEFT":"双 PEAK PCAN-USB FD  /  标准 CAN 1 Mbps  /  CAN0 右臂 · CAN1 左臂",
"USB HARDWARE CHECK":"USB 硬件检查","WAITING FOR CONNECTION COMMAND":"等待连接检查",
"Required: 2 × PEAK PCAN-USB FD (USB ID 0c72:0012)":"需要：2 个 PEAK PCAN-USB FD（USB ID 0c72:0012）",
"CONNECTION CONTROL":"连接控制","RETRY CONNECTION":"重新连接","RECONNECTING...":"正在重新连接...",
"CHECKING USB ADAPTERS AND CAN INTERFACES...":"正在检查 USB 适配器和 CAN 接口...",
"OPEN MOTOR CALIBRATION":"打开电机标定","MOTOR MANAGER":"电机管理器","INTEGRATED DEVICE TERMINAL":"设备集成终端",
"NOT CONNECTED":"未连接","WAITING FOR CONNECTION":"等待连接","USB DETECTION ERROR":"USB 检测错误","USB CHECK FAILED":"USB 检查失败",
"CONNECTED — BOTH PEAK ADAPTERS AND CAN0/CAN1 READY":"已连接 — 两个 PEAK 适配器及 CAN0/CAN1 均已就绪",
"USB DETECTED — CAN NOT CONFIGURED":"已检测到 USB — CAN 尚未配置","USB CONNECTION ERROR":"USB 连接错误",
"ROBOT CONTROL":"机器人控制","SIMULATION ENVIRONMENT":"仿真环境",
"Launch the bimanual MoveIt 2 simulation without connecting to real motors.":"启动双臂 MoveIt 2 仿真，不连接真实电机。",
"START SIMULATION":"启动仿真","STOP SIMULATION":"停止仿真","REAL ROBOT ENVIRONMENT":"真实机器人环境",
"Launch bimanual MoveIt 2 with the CAN 2.0 hardware interface.":"通过 CAN 2.0 硬件接口启动双臂 MoveIt 2。",
"START REAL ROBOT":"启动真实机器人","STOP REAL ROBOT":"停止真实机器人","LEFT ARM SERVO":"左臂伺服",
"Launch the left-arm MoveIt Servo interface using left_servo.launch.py.":"使用 left_servo.launch.py 启动左臂 MoveIt Servo 接口。",
"START LEFT SERVO":"启动左臂伺服","STOP LEFT SERVO":"停止左臂伺服","CSV SERVO PLAYER":"CSV 伺服轨迹执行器",
"Run openarmx_csv_servo_player.py in preview mode or send its trajectory to the real robot.":"以预览模式运行 openarmx_csv_servo_player.py，或将轨迹发送到真实机器人。",
"SELECT PYTHON FILE":"选择 Python 文件","RUN SELECTED FILE":"运行所选文件","START DRY RUN":"开始模拟运行",
"BACK HOME — LEFT ARM":"左臂返回原点","STOP BACK HOME":"停止返回原点","EXECUTE ON ROBOT":"在机器人上执行",
"STOP & HOLD":"停止并保持","RETRY STOP":"重试停止","STATUS: STANDBY":"状态：待机","BACK HOME: STANDBY":"返回原点：待机",
"PROCESS TERMINALS  /  LIVE OUTPUT":"进程终端  /  实时输出","REAL ROBOT":"真实机器人","SIMULATION":"仿真","LEFT SERVO":"左臂伺服",
"CONTROL / CSV PLAYER":"控制 / CSV 执行器","REAL ROBOT  /  MIT CONTROL GAINS":"真实机器人  /  MIT 控制增益",
"KP / KD FOR ARM JOINTS J1–J7 ONLY. Values are used by the V10 hardware write() path in MIT mode. CSP mode does not use these arm gains. Gripper J8 is intentionally excluded.":"仅适用于机械臂关节 J1–J7 的 KP / KD。数值在 MIT 模式下由 V10 硬件 write() 路径使用。CSP 模式不使用这些机械臂增益。夹爪 J8 不包含在内。",
"DEFAULTS FROM v10_simple_hardware.cpp  |  LEFT + RIGHT ARM  |  REAL ROBOT ONLY":"默认值来自 v10_simple_hardware.cpp  |  左臂 + 右臂  |  仅真实机器人",
"LEFT ARM":"左臂","RIGHT ARM":"右臂","JOINT":"关节","KP":"KP","KD":"KD",
"CONFIGURATION VERSION CONTROL":"配置版本管理","BACKUP VERSION":"备份版本","REFRESH":"刷新",
"SAVE CONFIG + BACKUP":"保存配置并备份","RESTORE SELECTED":"恢复所选版本","READ RUNTIME KP/KD":"读取运行时 KP/KD",
"APPLY TO RUNNING HARDWARE":"应用到运行中的硬件","OPEN HARDWARE SOURCE":"打开硬件源文件","BUILD HARDWARE":"编译硬件",
"RESTART REAL ROBOT + VERIFY":"重启真实机器人并验证","INTEGRATED BUILD TERMINAL":"集成编译终端",
"STATUS: LOCAL DEFAULT VALUES LOADED — NOT YET VERIFIED ON HARDWARE":"状态：已加载本地默认值 — 尚未在硬件上验证",
"STATUS: RUNTIME KP/KD READBACK SUCCESSFUL — ROS PARAMETER STORE":"状态：运行时 KP/KD 读取成功 — ROS 参数存储",
"STATUS: RUNTIME READ FAILED — CHECK REAL ROBOT / ROS DOMAIN":"状态：运行时读取失败 — 请检查真实机器人 / ROS 域",
"STATUS: APPLIED + VERIFIED — 28 ROS PARAMETERS READ BACK (MIT MODE REQUIRED)":"状态：已应用并验证 — 已回读 28 个 ROS 参数（需要 MIT 模式）",
"STATUS: APPLY / VERIFICATION FAILED":"状态：应用 / 验证失败",
"STATUS: BUILD SUCCESS — RESTART REAL ROBOT TO LOAD COMPILED DEFAULTS":"状态：编译成功 — 请重启真实机器人以加载编译后的默认值",
"STATUS: COLCON BUILD RUNNING — SEE INTEGRATED BUILD TERMINAL":"状态：Colcon 正在编译 — 请查看集成编译终端",
"STATUS: HARDWARE BUILD FAILED — CHECK LOG":"状态：硬件编译失败 — 请检查日志",
"STATUS: REAL ROBOT RESTARTING — RUNTIME VERIFY SCHEDULED":"状态：真实机器人正在重启 — 已安排运行时验证",
"STATUS: HARDWARE SOURCE OPENED — EDIT KP/KD DEFAULT ARRAYS, SAVE, THEN BUILD":"状态：已打开硬件源文件 — 编辑 KP/KD 默认数组，保存后编译",
"KP/KD UPDATED":"KP/KD 已更新","Process output will appear here...":"进程输出将显示在此处...",
"Preparing safe shutdown...":"正在准备安全关闭...","OPENARMX CONTROL STATION SHUTDOWN":"OPENARMX 控制站关闭",
"SHUT DOWN OPENARMX CONTROL STATION":"关闭 OPENARMX 控制站","SHUTDOWN INCOMPLETE":"关闭未完成",
"CONTINUE ANYWAY":"仍然继续","RETRY CHECKS":"重试检查","PROCESS SCAN":"进程扫描","SESSION CLEANUP":"会话清理",
"ROS 2 DAEMON":"ROS 2 守护进程","FINAL VERIFY":"最终验证","Preparing startup checks...":"正在准备启动检查...",
"STARTUP ENVIRONMENT VERIFIED":"启动环境已验证","SYSTEM READY":"系统就绪",
"STARTUP CHECK INCOMPLETE — HARDWARE READINESS IS NOT TESTED HERE":"启动检查未完成 — 此处不会测试硬件是否就绪",
"RETRYING ROS 2 / RViz CLEANUP...":"正在重试清理 ROS 2 / RViz...","CLEANUP INCOMPLETE — REVIEW AND RETRY":"清理未完成 — 请检查并重试",
"장치 상태 검사 중입니다. 잠시 후 다시 누르십시오.":"正在检查设备状态，请稍后重试。",
"자동 CAN 연결 중...":"正在自动连接 CAN...","CAN 재연결을 실행합니다...":"正在执行 CAN 重新连接...",
"CAN0  /  RIGHT ARM":"CAN0  /  右臂","CAN1  /  LEFT ARM":"CAN1  /  左臂",
"CAN0 CAN LINK UP":"CAN0 CAN 已连接","CAN1 CAN LINK UP":"CAN1 CAN 已连接",
"STATUS: DIRECTORY NOT FOUND":"状态：目录不存在","STATUS: INVALID LAUNCH CONFIGURATION":"状态：启动配置无效",
"STATUS: SCRIPT NOT FOUND":"状态：脚本不存在","STATUS: OPENING TERMINAL...":"状态：正在打开终端...",
"STATUS: NOT RUNNING":"状态：未运行","STATUS: REQUESTING ROS 2 SHUTDOWN...":"状态：正在请求关闭 ROS 2...",
"STATUS: PROCESS ID NOT AVAILABLE — RETRY STOP":"状态：无法获取进程 ID — 请重试停止",
"STATUS: STOP & HOLD — WAITING FOR MOVEIT / SERVO":"状态：停止并保持 — 正在等待 MoveIt / Servo",
"STATUS: GRACEFUL SHUTDOWN REQUESTED":"状态：已请求正常关闭","STATUS: STOP REQUEST PENDING — VERIFY ROBOT":"状态：停止请求待处理 — 请确认机器人状态",
"STATUS: STOPPED — PROCESS GROUP CLEANED":"状态：已停止 — 进程组已清理",
"STATUS: VERIFYING PROCESS GROUP EXIT...":"状态：正在验证进程组退出...",
"STATUS: CHECKING REMAINING ROS PROCESSES...":"状态：正在检查剩余 ROS 进程...",
"STATUS: PROCESS LAUNCH ERROR":"状态：进程启动错误","STATUS: PROGRAM NOT FOUND":"状态：程序不存在",
"STATUS: CSV PLAYER IS NOT RUNNING":"状态：CSV 执行器未运行","STATUS: UPDATE CSV PLAYER FOR SAFE STOP":"状态：请更新 CSV 执行器以支持安全停止",
"STATUS: HARDWARE BUILD FAILED — CHECK LOG":"状态：硬件编译失败 — 请检查日志",
"USB 검사 오류:":"USB 检查错误：","CAN 연결 실행 오류:":"CAN 连接执行错误：",
"Motor Calibration Not Found":"未找到电机标定程序","Motor Calibration Launch Error":"电机标定启动错误",
"Motor Manager Not Found":"未找到电机管理器","Motor Manager Launch Error":"电机管理器启动错误",
"CAN Connection Error":"CAN 连接错误","Launch Directory Not Found":"未找到启动目录",
"Launch Configuration Error":"启动配置错误","MoveIt Directory Not Found":"未找到 MoveIt 目录",
"Launch Script Not Found":"未找到启动脚本","CSV Servo Player Is Running":"CSV 伺服执行器正在运行",
"Backhome Script Not Found":"未找到返回原点程序","Invalid Python Program":"Python 程序无效",
"Python Program Not Found":"未找到 Python 程序","Cannot Verify CSV Player":"无法验证 CSV 执行器",
"CSV Player Requires STOP & HOLD Update":"CSV 执行器需要更新 STOP & HOLD 功能",
"PYTHON PROGRAM EXECUTION":"Python 程序执行","REAL ROBOT START":"启动真实机器人",
"Backup Failed":"备份失败","No Backup":"没有备份","Restore Failed":"恢复失败",
"Runtime Read Failed":"运行时读取失败","Open Hardware Source Failed":"打开硬件源文件失败",
"BUILD OPENARMX HARDWARE":"编译 OPENARMX 硬件","Hardware Build Failed":"硬件编译失败",
"Robot Control Unavailable":"机器人控制不可用","Real Robot Already Running":"真实机器人已在运行",
"KP/KD Apply Failed":"应用 KP/KD 失败","HARDWARE BUILD COMPLETE":"硬件编译完成",
"CONFIG FILE:":"配置文件：","LEFT ARM JOINT LIMITS  /  RADIANS":"左臂关节限位  /  弧度",
"Limit detour distances (m): ":"限位绕行距离（米）：",
"STARTUP CHECK ERROR:":"启动检查错误：","FINAL STATUS       : READY — ROS 2 AND RViz ARE STOPPED":"最终状态：就绪 — ROS 2 和 RViz 已停止",
"FINAL STATUS       : ATTENTION REQUIRED":"最终状态：需要处理","STOPPING ALL DETECTED ROS 2 / RViz PROCESSES":"正在停止所有检测到的 ROS 2 / RViz 进程",
"STOPPING ROS 2 CLI DAEMON":"正在停止 ROS 2 CLI 守护进程","VERIFYING THAT ROS 2 / RViz ARE STOPPED":"正在验证 ROS 2 / RViz 已停止",
"01  PROCESS SCAN":"01  进程扫描","02  SESSION CLEANUP":"02  会话清理","03  ROS 2 DAEMON":"03  ROS 2 守护进程","04  FINAL VERIFY":"04  最终验证",
"[01/04] SCANNING ACTIVE ROS 2 / RViz PROCESSES":"[01/04] 正在扫描活动的 ROS 2 / RViz 进程",
"[02/04] CLEANING THE PREVIOUS ROS 2 / RViz SESSION":"[02/04] 正在清理之前的 ROS 2 / RViz 会话",
"[03/04] STOPPING / VERIFYING ROS 2 CLI DAEMON":"[03/04] 正在停止并验证 ROS 2 CLI 守护进程",
"[04/04] VERIFYING FINAL SYSTEM STATE":"[04/04] 正在验证最终系统状态",
"STOPPING ALL DETECTED ROS 2 / RViz PROCESSES":"正在停止所有检测到的 ROS 2 / RViz 进程",
"STOPPING ROS 2 CLI DAEMON":"正在停止 ROS 2 CLI 守护进程",
"VERIFYING THAT ROS 2 / RViz ARE STOPPED":"正在验证 ROS 2 / RViz 已停止",
"STARTUP ENVIRONMENT VERIFIED":"启动环境已验证",
"FINAL STATUS       : READY — ROS 2 AND RViz ARE STOPPED":"最终状态：就绪 — ROS 2 和 RViz 已停止",
"FINAL STATUS       : ATTENTION REQUIRED":"最终状态：需要处理",
"USB OK —":"USB 正常 —","USB CONNECTION ERROR —":"USB 连接错误 —"," CAN LINK UP":" CAN 已连接",
"STATUS:":"状态：","SYSTEM STANDBY":"系统待机",
"Cannot find the dashboard file:":"找不到控制面板文件：","Cannot find the Motor Manager script:":"找不到电机管理器脚本：",
"Cannot find directory:":"找不到目录：","Neither a ROS 2 launch command nor a shell script was provided.":"未提供 ROS 2 启动命令或 shell 脚本。",
"Cannot find launch script:":"找不到启动脚本：","Cannot find program:":"找不到程序：",
"Stop the CSV Servo Player before sending the arm home.":"发送机械臂返回原点命令前，请先停止 CSV 伺服执行器。",
"ROBOT CONTROL page is not connected.":"机器人控制页面尚未连接。",
"All 28 KP/KD ROS parameters were applied and verified by ROS parameter readback.":"全部 28 个 KP/KD ROS 参数已应用，并通过 ROS 参数回读完成验证。",
"openarmx_hardware build completed successfully.":"openarmx_hardware 编译成功完成。",
"Preparing startup checks...":"正在准备启动检查..."
}
EN = {
"LANGUAGE":"LANGUAGE","01  DEVICE CONNECTION":"01  DEVICE CONNECTION","02  ROBOT CONTROL":"02  ROBOT CONTROL","03  PARAMETERS":"03  PARAMETERS",
"OPEN MOTOR CALIBRATION":"OPEN MOTOR CALIBRATION","MOTOR MANAGER":"MOTOR MANAGER","RETRY CONNECTION":"RETRY CONNECTION",
"RECONNECTING...":"RECONNECTING...","CHECKING USB ADAPTERS AND CAN INTERFACES...":"CHECKING USB ADAPTERS AND CAN INTERFACES...",
"START SIMULATION":"START SIMULATION","START REAL ROBOT":"START REAL ROBOT","START LEFT SERVO":"START LEFT SERVO",
"STOP & HOLD":"STOP & HOLD","PROCESS TERMINALS  /  LIVE OUTPUT":"PROCESS TERMINALS  /  LIVE OUTPUT",
"REAL ROBOT  /  MIT CONTROL GAINS":"REAL ROBOT  /  MIT CONTROL GAINS","CONFIGURATION VERSION CONTROL":"CONFIGURATION VERSION CONTROL",
"BACKUP VERSION":"BACKUP VERSION","SAVE CONFIG + BACKUP":"SAVE CONFIG + BACKUP","RESTORE SELECTED":"RESTORE SELECTED",
"READ RUNTIME KP/KD":"READ RUNTIME KP/KD","APPLY TO RUNNING HARDWARE":"APPLY TO RUNNING HARDWARE",
"OPEN HARDWARE SOURCE":"OPEN HARDWARE SOURCE","BUILD HARDWARE":"BUILD HARDWARE","RESTART REAL ROBOT + VERIFY":"RESTART REAL ROBOT + VERIFY",
"INTEGRATED BUILD TERMINAL":"INTEGRATED BUILD TERMINAL","CONTINUE ANYWAY":"CONTINUE ANYWAY","RETRY CHECKS":"RETRY CHECKS",
"PROCESS SCAN":"PROCESS SCAN","SESSION CLEANUP":"SESSION CLEANUP","ROS 2 DAEMON":"ROS 2 DAEMON","FINAL VERIFY":"FINAL VERIFY",
"장치 상태 검사 중입니다. 잠시 후 다시 누르십시오.":"Device status is being checked. Please try again shortly.",
"자동 CAN 연결 중...":"Automatically connecting CAN...","CAN 재연결을 실행합니다...":"Retrying CAN connection...",
"USB 검사 오류:":"USB inspection error:","CAN 연결 실행 오류:":"CAN connection execution error:",
"STATUS: DIRECTORY NOT FOUND":"STATUS: DIRECTORY NOT FOUND","STATUS: INVALID LAUNCH CONFIGURATION":"STATUS: INVALID LAUNCH CONFIGURATION",
"STATUS: SCRIPT NOT FOUND":"STATUS: SCRIPT NOT FOUND","STATUS: OPENING TERMINAL...":"STATUS: OPENING TERMINAL...",
"STATUS: NOT RUNNING":"STATUS: NOT RUNNING","STATUS: REQUESTING ROS 2 SHUTDOWN...":"STATUS: REQUESTING ROS 2 SHUTDOWN...",
"STATUS: PROCESS ID NOT AVAILABLE — RETRY STOP":"STATUS: PROCESS ID NOT AVAILABLE — RETRY STOP",
"STATUS: STOP & HOLD — WAITING FOR MOVEIT / SERVO":"STATUS: STOP & HOLD — WAITING FOR MOVEIT / SERVO",
"STATUS: GRACEFUL SHUTDOWN REQUESTED":"STATUS: GRACEFUL SHUTDOWN REQUESTED",
"STATUS: STOP REQUEST PENDING — VERIFY ROBOT":"STATUS: STOP REQUEST PENDING — VERIFY ROBOT",
"STATUS: STOPPED — PROCESS GROUP CLEANED":"STATUS: STOPPED — PROCESS GROUP CLEANED",
"STATUS: VERIFYING PROCESS GROUP EXIT...":"STATUS: VERIFYING PROCESS GROUP EXIT...",
"STATUS: CHECKING REMAINING ROS PROCESSES...":"STATUS: CHECKING REMAINING ROS PROCESSES...",
"STATUS: PROCESS LAUNCH ERROR":"STATUS: PROCESS LAUNCH ERROR","STATUS: PROGRAM NOT FOUND":"STATUS: PROGRAM NOT FOUND",
"STATUS: CSV PLAYER IS NOT RUNNING":"STATUS: CSV PLAYER IS NOT RUNNING",
"STATUS: UPDATE CSV PLAYER FOR SAFE STOP":"STATUS: UPDATE CSV PLAYER FOR SAFE STOP",
"장치 상태 검사 중입니다. 잠시 후 다시 누르십시오.":"Device status is being checked. Please try again shortly.",
"자동 CAN 연결 중...":"Automatically connecting CAN...","CAN 재연결을 실행합니다...":"Retrying CAN connection...",
"USB 검사 오류:":"USB inspection error:","CAN 연결 실행 오류:":"CAN connection execution error:"
}

ZH.update({
"RIGHT ARM":"右臂","CAN0  /  RIGHT ARM":"CAN0  /  右臂","CAN1  /  LEFT ARM":"CAN1  /  左臂",
"USB OK —":"USB 正常 —","USB CONNECTION ERROR —":"USB 连接错误 —"," CAN LINK UP":" CAN 已连接",
"USB CHECK FAILED":"USB 检查失败","CAN NOT CONFIGURED":"CAN 尚未配置",
"STATUS: DIRECTORY NOT FOUND":"状态：目录不存在","STATUS: INVALID LAUNCH CONFIGURATION":"状态：启动配置无效",
"STATUS: SCRIPT NOT FOUND":"状态：脚本不存在","STATUS: OPENING TERMINAL...":"状态：正在打开终端...",
"STATUS: NOT RUNNING":"状态：未运行","STATUS: REQUESTING ROS 2 SHUTDOWN...":"状态：正在请求关闭 ROS 2...",
"STATUS: PROCESS ID NOT AVAILABLE — RETRY STOP":"状态：无法获取进程 ID — 请重试停止",
"STATUS: STOP & HOLD — WAITING FOR MOVEIT / SERVO":"状态：停止并保持 — 正在等待 MoveIt / Servo",
"STATUS: GRACEFUL SHUTDOWN REQUESTED":"状态：已请求正常关闭","STATUS: STOP REQUEST PENDING — VERIFY ROBOT":"状态：停止请求待处理 — 请确认机器人状态",
"STATUS: STOPPED — PROCESS GROUP CLEANED":"状态：已停止 — 进程组已清理","STATUS: VERIFYING PROCESS GROUP EXIT...":"状态：正在验证进程组退出...",
"STATUS: CHECKING REMAINING ROS PROCESSES...":"状态：正在检查剩余 ROS 进程...","STATUS: PROCESS LAUNCH ERROR":"状态：进程启动错误",
"STATUS: PROGRAM NOT FOUND":"状态：程序不存在","STATUS: CSV PLAYER IS NOT RUNNING":"状态：CSV 执行器未运行",
"STATUS: UPDATE CSV PLAYER FOR SAFE STOP":"状态：请更新 CSV 执行器以支持安全停止",
"STATUS: HARDWARE BUILD FAILED — CHECK LOG":"状态：硬件编译失败 — 请检查日志",
"STATUS: CONFIGURATION BACKED UP":"状态：配置已备份","STATUS: BACKUP LOADED INTO EDITOR":"状态：备份已载入编辑器",
"USB 검사 오류:":"USB 检查错误：","CAN 연결 실행 오류:":"CAN 连接执行错误：",
"Motor Calibration Not Found":"未找到电机标定程序","Motor Calibration Launch Error":"电机标定启动错误",
"Motor Manager Not Found":"未找到电机管理器","Motor Manager Launch Error":"电机管理器启动错误",
"CAN Connection Error":"CAN 连接错误","Launch Directory Not Found":"未找到启动目录",
"Launch Configuration Error":"启动配置错误","MoveIt Directory Not Found":"未找到 MoveIt 目录",
"Launch Script Not Found":"未找到启动脚本","Backhome Script Not Found":"未找到返回原点程序",
"Invalid Python Program":"Python 程序无效","Python Program Not Found":"未找到 Python 程序",
"Cannot Verify CSV Player":"无法验证 CSV 执行器","CSV Player Requires STOP & HOLD Update":"CSV 执行器需要更新 STOP & HOLD 功能",
"PYTHON PROGRAM EXECUTION":"Python 程序执行","REAL ROBOT START":"启动真实机器人",
"Backup Failed":"备份失败","No Backup":"没有备份","Restore Failed":"恢复失败",
"Runtime Read Failed":"运行时读取失败","Open Hardware Source Failed":"打开硬件源文件失败",
"BUILD OPENARMX HARDWARE":"编译 OPENARMX 硬件","Hardware Build Failed":"硬件编译失败",
"Robot Control Unavailable":"机器人控制不可用","Real Robot Already Running":"真实机器人已在运行",
"KP/KD Apply Failed":"应用 KP/KD 失败","HARDWARE BUILD COMPLETE":"硬件编译完成",
"CONFIG FILE:":"配置文件：","LEFT ARM JOINT LIMITS  /  RADIANS":"左臂关节限位  /  弧度",
"Limit detour distances (m): ":"限位绕行距离（米）：",
"01  PROCESS SCAN":"01  进程扫描","02  SESSION CLEANUP":"02  会话清理","03  ROS 2 DAEMON":"03  ROS 2 守护进程","04  FINAL VERIFY":"04  最终验证",
"[01/04] SCANNING ACTIVE ROS 2 / RViz PROCESSES":"[01/04] 正在扫描活动的 ROS 2 / RViz 进程",
"[02/04] CLEANING THE PREVIOUS ROS 2 / RViz SESSION":"[02/04] 正在清理之前的 ROS 2 / RViz 会话",
"[03/04] STOPPING / VERIFYING ROS 2 CLI DAEMON":"[03/04] 正在停止并验证 ROS 2 CLI 守护进程",
"[04/04] VERIFYING FINAL SYSTEM STATE":"[04/04] 正在验证最终系统状态",
"STOPPING ALL DETECTED ROS 2 / RViz PROCESSES":"正在停止所有检测到的 ROS 2 / RViz 进程",
"STOPPING ROS 2 CLI DAEMON":"正在停止 ROS 2 CLI 守护进程",
"VERIFYING THAT ROS 2 / RViz ARE STOPPED":"正在验证 ROS 2 / RViz 已停止",
"FINAL STATUS       : READY — ROS 2 AND RViz ARE STOPPED":"最终状态：就绪 — ROS 2 和 RViz 已停止",
"FINAL STATUS       : ATTENTION REQUIRED":"最终状态：需要处理",
"Cannot find the dashboard file:":"找不到控制面板文件：","Cannot find the Motor Manager script:":"找不到电机管理器脚本：",
"Cannot find directory:":"找不到目录：","Neither a ROS 2 launch command nor a shell script was provided.":"未提供 ROS 2 启动命令或 shell 脚本。",
"Cannot find launch script:":"找不到启动脚本：","Cannot find program:":"找不到程序：",
"Stop the CSV Servo Player before sending the arm home.":"发送机械臂返回原点命令前，请先停止 CSV 伺服执行器。",
"ROBOT CONTROL page is not connected.":"机器人控制页面尚未连接。",
"openarmx_hardware build completed successfully.":"openarmx_hardware 编译成功完成。",
"SHUTDOWN INCOMPLETE":"关闭未完成","Preparing safe shutdown...":"正在准备安全关闭..."
});
ZH.update({
"RETURN LEFT ARM TO HOME":"使左臂返回原点",
"STATUS: EXITED":"状态：已退出","STATUS: BUILD TERMINAL ERROR —":"状态：编译终端错误 —",
"STATUS: CONFIGURATION BACKED UP":"状态：配置已备份","STATUS: BACKUP LOADED INTO EDITOR":"状态：备份已载入编辑器",
"STATUS: LOCAL DEFAULT VALUES LOADED — NOT YET VERIFIED ON HARDWARE":"状态：已加载本地默认值 — 尚未在硬件上验证",
"STATUS: RUNTIME KP/KD READBACK SUCCESSFUL — ROS PARAMETER STORE":"状态：运行时 KP/KD 读取成功 — ROS 参数存储",
"STATUS: RUNTIME READ FAILED — CHECK REAL ROBOT / ROS DOMAIN":"状态：运行时读取失败 — 请检查真实机器人 / ROS 域",
"STATUS: APPLIED + VERIFIED — 28 ROS PARAMETERS READ BACK (MIT MODE REQUIRED)":"状态：已应用并验证 — 已回读 28 个 ROS 参数（需要 MIT 模式）",
"STATUS: APPLY / VERIFICATION FAILED":"状态：应用 / 验证失败",
"STATUS: BUILD SUCCESS — RESTART REAL ROBOT TO LOAD COMPILED DEFAULTS":"状态：编译成功 — 请重启真实机器人以加载编译后的默认值",
"STATUS: COLCON BUILD RUNNING — SEE INTEGRATED BUILD TERMINAL":"状态：Colcon 正在编译 — 请查看集成编译终端",
"STATUS: HARDWARE BUILD FAILED — CHECK LOG":"状态：硬件编译失败 — 请检查日志",
"STATUS: REAL ROBOT RESTARTING — RUNTIME VERIFY SCHEDULED":"状态：真实机器人正在重启 — 已安排运行时验证",
"STATUS: HARDWARE SOURCE OPENED — EDIT KP/KD DEFAULT ARRAYS, SAVE, THEN BUILD":"状态：已打开硬件源文件 — 编辑 KP/KD 默认数组，保存后编译",
"STATUS: PROGRAM NOT FOUND":"状态：程序不存在","STATUS: CSV PLAYER IS NOT RUNNING":"状态：CSV 执行器未运行",
"STATUS: UPDATE CSV PLAYER FOR SAFE STOP":"状态：请更新 CSV 执行器以支持安全停止",
"OPENARMX CSV SERVO PLAYER CONFIGURATION":"OPENARMX CSV 伺服执行器配置",
"LEFT ARM JOINT LIMITS  /  RADIANS":"左臂关节限位  /  弧度",
"Limit detour distances (m): ":"限位绕行距离（米）：",
"PYTHON PROGRAM EXECUTION":"Python 程序执行","REAL ROBOT START":"启动真实机器人",
"SHUT DOWN OPENARMX CONTROL STATION":"关闭 OPENARMX 控制站",
"Some ROS 2/RViz processes could not be confirmed stopped. The Control Station will remain open.":"无法确认部分 ROS 2/RViz 进程已停止。控制站将保持打开。",
"A shutdown step failed. The Control Station will remain open so you can inspect the issue.":"关闭步骤失败。控制站将保持打开，以便检查问题。",
"All ROS/RViz services are stopped. Control Station is closing.":"所有 ROS/RViz 服务均已停止。控制站正在关闭。",
"FINAL CHECK: PASS — no ROS 2 or RViz processes remain.":"最终检查：通过 — 没有剩余 ROS 2 或 RViz 进程。",
"Closing the Control Station will stop all jobs launched by this application, including their ROS 2 process groups and embedded terminal sessions.":"关闭控制站将停止此应用程序启动的所有任务，包括其 ROS 2 进程组和嵌入式终端会话。",
"Continue with complete shutdown?":"是否继续完全关闭？",
"Active jobs:":"正在运行的任务：",
"All 28 KP/KD ROS parameters were applied and verified by ROS parameter readback.":"全部 28 个 KP/KD ROS 参数已应用，并通过 ROS 参数回读完成验证。",
"colcon build did not complete successfully. Exit code:":"colcon build 未成功完成。退出代码：",
"openarmx_hardware build completed successfully.":"openarmx_hardware 编译成功完成。",
"BACKUP VERSION":"备份版本","RESTORE SELECTED":"恢复所选版本"
});

EN.update({
"장치 상태 검사 중입니다. 잠시 후 다시 누르십시오.":"Device status is being checked. Please try again shortly.",
"자동 CAN 연결 중...":"Automatically connecting CAN...","CAN 재연결을 실행합니다...":"Retrying CAN connection...",
"USB 검사 오류:":"USB inspection error:","CAN 연결 실행 오류:":"CAN connection execution error:",
"PEAK 어댑터 2개가 필요하지만":"2 PEAK adapters are required, but only",
"개만 감지되었습니다.":" detected.",
"USB 연결을 확인하면 자동으로 다시 연결합니다.":"Check the USB connection; automatic reconnection will be attempted.",
"USB를 다시 연결하면 자동으로 복구합니다.":"The connection will recover automatically after the USB adapter is reconnected.",
"RETRY CONNECTION을 누르십시오.":"Press RETRY CONNECTION.",
"자동 재연결을 시도합니다.":"Automatic reconnection will be attempted.",
"USB 장치 검사 중입니다. 잠시 기다려 주십시오.":"Checking USB devices. Please wait.",
"관리자 인증이 취소되었거나 실패했습니다.":"Administrator authorization was cancelled or failed."
});

ZH.update({
"USB 연결 오류:":"USB 连接错误：",
"PEAK 어댑터 2개가 필요하지만":"需要 2 个 PEAK 适配器，但目前仅检测到",
"개만 감지되었습니다.":"个。",
"USB 연결을 확인하면 자동으로 다시 연결합니다.":"请检查 USB 连接，系统将自动重试连接。",
"USB를 다시 연결하면 자동으로 복구합니다.":"重新连接 USB 后，系统将自动恢复。",
"CAN 통신 오류:":"CAN 通信错误：",
"관리자 인증이 취소되었거나 실패했습니다. RETRY CONNECTION을 누르십시오.":"管理员授权已取消或失败。请点击“重新连接”。",
"자동 재연결을 시도합니다.":"系统将尝试自动重新连接。",
"USB 장치 검사 중입니다. 잠시 기다려 주십시오.":"正在检查 USB 设备，请稍候。",
"CAN CONNECTION / RECOVERY IN PROGRESS":"CAN 连接 / 恢复进行中",
"RETURN LEFT ARM TO HOME":"使左臂返回原点",
"This command will move the REAL LEFT ARM using backhome.py.":"此命令将通过 backhome.py 移动真实左臂。",
"Make sure the robot workspace is clear and it is safe to move.":"请确认机器人工作区域畅通且移动安全。",
"Continue?":"是否继续？",
"Please select an existing .py file.":"请选择一个已存在的 .py 文件。",
"The selected file must have a .py extension.":"所选文件必须使用 .py 扩展名。",
"Cannot read selected player source:":"无法读取所选执行器源文件：",
"Real execution of the original CSV Servo Player is blocked ":"原始 CSV 伺服执行器的真实执行已被阻止，",
"because its source does not contain the expected controlled ":"因为其源文件未包含预期的受控",
"trajectory-cancellation and SIGINT handling.":"轨迹取消和 SIGINT 处理逻辑。",
"The selected Python program will be executed.":"即将执行所选 Python 程序。",
"If this program commands the real robot, the robot may move.":"如果该程序控制真实机器人，机器人可能会移动。",
"STOP & HOLD sends SIGINT to the managed process group.":"“停止并保持”会向受管理的进程组发送 SIGINT。",
"A selected custom script must implement its own safe ":"所选自定义脚本必须自行实现安全的",
"SIGINT / trajectory-cancellation handling; the Control ":"SIGINT / 轨迹取消处理；控制站",
"Station cannot guarantee that an arbitrary script will ":"无法保证任意脚本都能安全地",
"stop the robot safely.":"停止机器人。",
"Confirm the robot workspace is clear. Continue?":"请确认机器人工作区域畅通。是否继续？",
"This will start MoveIt 2 with the real robot CAN hardware interface.":"此操作将通过真实机器人 CAN 硬件接口启动 MoveIt 2。",
"Make sure the robot area is clear and both CAN interfaces are correctly connected.":"请确认机器人区域畅通，且两个 CAN 接口均已正确连接。",
"Do you want to continue?":"是否继续？",
"The selected backup is loaded into the editor. Apply these values to the running ":"所选备份已载入编辑器。是否将这些数值应用到正在运行的",
"REAL ROBOT now?":"真实机器人？",
"This sends dynamic ROS parameters and requires MIT mode.":"此操作将发送动态 ROS 参数，并要求使用 MIT 模式。",
"This confirms the ROS parameter values and callback update path; it is not a ":"此操作仅确认 ROS 参数值和回调更新路径，并非",
"separate readback from the motor firmware. Confirm the hardware is operating in MIT mode.":"从电机固件单独回读。请确认硬件正在 MIT 模式下运行。",
"This operation will:":"此操作将执行以下操作：",
"Locate the current v10_simple_hardware.cpp source file.":"定位当前的 v10_simple_hardware.cpp 源文件。",
"Create a timestamped backup of that source file.":"为该源文件创建带时间戳的备份。",
"Gracefully stop Simulation, CSV Servo Player, Back Home, Left Servo, Real Robot, Motor Manager and Motor Calibration if running.":"如果仿真、CSV 执行器、返回原点、左臂伺服、真实机器人、电机管理器或电机标定正在运行，则正常停止这些进程。",
"Build the existing openarmx_hardware source with colcon.":"使用 colcon 编译现有 openarmx_hardware 源码。",
"IMPORTANT: The GUI will NOT edit or overwrite any KP/KD values in the C++ file.":"重要：图形界面不会编辑或覆盖 C++ 文件中的任何 KP/KD 数值。",
"First use OPEN HARDWARE SOURCE, edit kp_values_ / kd_values_ manually, save the file, then build.":"请先使用“打开硬件源文件”手动编辑 kp_values_ / kd_values_，保存文件后再编译。",
"The robot must be stationary. Keep the physical E-stop accessible.":"机器人必须保持静止，并确保可以随时触及实体急停按钮。",
"Runtime readback verifies ROS parameter values, not motor-firmware feedback.":"运行时回读验证的是 ROS 参数值，而不是电机固件反馈。",
"Use RESTART REAL ROBOT + VERIFY, then READ RUNTIME KP/KD.":"请使用“重启真实机器人并验证”，然后执行“读取运行时 KP/KD”。"
});

def get_language():
    value = _SETTINGS.value("language", "zh", type=str)
    return value if value in ("zh", "en") else "zh"

def current_language():
    return _LANGUAGE

def translate(source):
    if source is None:
        return source
    value = str(source)
    mapping = EN if _LANGUAGE == "en" else ZH
    if value in mapping:
        return mapping[value]
    # Also translate known phrases embedded in dynamic status and dialog text.
    for source, target in sorted(mapping.items(), key=lambda item: len(item[0]), reverse=True):
        if len(source) >= 8 and source in value:
            value = value.replace(source, target)
    if _LANGUAGE == "zh":
        replacements = (
            ("USB OK —", "USB 正常 —"),
            ("USB CONNECTION ERROR —", "USB 连接错误 —"),
            (" CAN LINK UP", " CAN 已连接"),
            ("STATUS: EXITED", "状态：已退出"),
            ("STATUS: BUILD TERMINAL ERROR —", "状态：编译终端错误 —"),
            ("STATUS: CONFIGURATION BACKED UP", "状态：配置已备份"),
            ("STATUS: BACKUP LOADED INTO EDITOR", "状态：备份已载入编辑器"),
            ("RETURN LEFT ARM TO HOME", "使左臂返回原点"),
            ("OPENARMX CSV SERVO PLAYER CONFIGURATION", "OPENARMX CSV 伺服执行器配置"),
            ("STATUS:", "状态："),
            ("USB 검사 오류:", "USB 检查错误："),
            ("CAN 연결 실행 오류:", "CAN 连接执行错误："),
            ("STATUS: EXITED", "状态：已退出"),
            ("STATUS: BUILD TERMINAL ERROR —", "状态：编译终端错误 —"),
            ("STATUS: CONFIGURATION BACKED UP", "状态：配置已备份"),
            ("STATUS: BACKUP LOADED INTO EDITOR", "状态：备份已载入编辑器"),
            ("RETURN LEFT ARM TO HOME", "使左臂返回原点"),
            ("OPENARMX CSV SERVO PLAYER CONFIGURATION", "OPENARMX CSV 伺服执行器配置"),
            ("자동 CAN 연결 중...", "正在自动连接 CAN..."),
            ("CAN 재연결을 실행합니다...", "正在执行 CAN 重新连接..."),
            ("장치 상태 검사 중입니다. 잠시 후 다시 누르십시오.", "正在检查设备状态，请稍后重试。"),
            ("Closing the Control Station will stop all jobs launched by this application,", "关闭控制站将停止此应用程序启动的所有任务，"),
            ("Active jobs:", "正在运行的任务："),
            ("Continue with complete shutdown?", "是否继续完全关闭？"),
            ("This operation will:", "此操作将执行以下操作："),
            ("The Real Robot process is already running.", "真实机器人进程已经在运行。"),
            ("Use READ RUNTIME KP/KD to verify it.", "请使用“读取运行时 KP/KD”进行验证。"),
            ("There is no saved KP/KD backup to restore.", "没有可恢复的 KP/KD 备份。"),
            ("Exit code:", "退出代码："),
            ("Stop the CSV Servo Player before sending the arm home.", "发送机械臂返回原点命令前，请先停止 CSV 伺服执行器。"),
            ("ROBOT CONTROL page is not connected.", "机器人控制页面尚未连接。"),
            ("USB 연결 오류:", "USB 连接错误："),
            ("CAN 통신 오류:", "CAN 通信错误："),
            ("관리자 인증이 취소되었거나 실패했습니다.", "管理员授权已取消或失败。"),
            ("자동 재연결을 시도합니다.", "系统将尝试自动重新连接。"),
            ("USB 장치 검사 중입니다. 잠시 기다려 주십시오.", "正在检查 USB 设备，请稍候。"),
        )
        for source, target in replacements:
            value = value.replace(source, target)
    else:
        replacements = (
            ("장치 상태 검사 중입니다. 잠시 후 다시 누르십시오.", "Device status is being checked. Please try again shortly."),
            ("자동 CAN 연결 중...", "Automatically connecting CAN..."),
            ("CAN 재연결을 실행합니다...", "Retrying CAN connection..."),
            ("USB 검사 오류:", "USB inspection error:"),
            ("CAN 연결 실행 오류:", "CAN connection execution error:"),
            ("USB 연결 오류:", "USB connection error:"),
            ("CAN 통신 오류:", "CAN communication error:"),
            ("관리자 인증이 취소되었거나 실패했습니다.", "Administrator authorization was cancelled or failed."),
            ("RETRY CONNECTION을 누르십시오.", "Press RETRY CONNECTION."),
            ("자동 재연결을 시도합니다.", "Automatic reconnection will be attempted."),
            ("USB 장치 검사 중입니다. 잠시 기다려 주십시오.", "Checking USB devices. Please wait."),
        )
        for source, target in replacements:
            value = value.replace(source, target)
    return value

def register_widget(widget):
    _WIDGETS.append(weakref.ref(widget))

def set_language(language, persist=True):
    global _LANGUAGE
    _LANGUAGE = language if language in ("zh", "en") else "zh"
    if persist:
        _SETTINGS.setValue("language", _LANGUAGE)
    alive = []
    for reference in _WIDGETS:
        widget = reference()
        if widget is None:
            continue
        alive.append(reference)
        try:
            widget.retranslate()
        except RuntimeError:
            continue
    _WIDGETS[:] = alive
