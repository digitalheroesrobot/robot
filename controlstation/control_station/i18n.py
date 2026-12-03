"""Lightweight runtime language support for the Control Station."""

import weakref
import re
from PySide6.QtCore import QSettings

_LANGUAGE = "zh"
_WIDGETS = []
_SETTINGS = QSettings("DigitalHeroesRobot", "OpenArmXControlStation")

ZH = {
"PAINTING ROBOT CONTROL SYSTEM":"喷涂机器人控制系统",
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
"ZERO CALIBRATION":"零点校准","ACCEPTABLE ZERO POSITION ERROR":"允许的零点位置误差",
"SAVED AUTOMATICALLY":"已自动保存",
"Applied to each of the 15 arm motors. Communication, fault, and motion checks remain mandatory.":"此误差适用于全部 15 个机械臂电机。通信、故障和运动检查仍为必需条件。",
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
"Device status is being checked. Please try again shortly.":"正在检查设备状态，请稍后重试。",
"Automatically connecting CAN...":"正在自动连接 CAN...","Retrying CAN connection...":"正在执行 CAN 重新连接...",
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
"USB inspection error:":"USB 检查错误：","CAN connection setup error:":"CAN 连接执行错误：",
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
"REAL ROBOT  /  MIT CONTROL GAINS":"REAL ROBOT  /  MIT CONTROL GAINS",
"ZERO CALIBRATION":"ZERO CALIBRATION","ACCEPTABLE ZERO POSITION ERROR":"ACCEPTABLE ZERO POSITION ERROR",
"SAVED AUTOMATICALLY":"SAVED AUTOMATICALLY",
"Applied to each of the 15 arm motors. Communication, fault, and motion checks remain mandatory.":"Applied to each of the 15 arm motors. Communication, fault, and motion checks remain mandatory.",
"CONFIGURATION VERSION CONTROL":"CONFIGURATION VERSION CONTROL",
"BACKUP VERSION":"BACKUP VERSION","SAVE CONFIG + BACKUP":"SAVE CONFIG + BACKUP","RESTORE SELECTED":"RESTORE SELECTED",
"READ RUNTIME KP/KD":"READ RUNTIME KP/KD","APPLY TO RUNNING HARDWARE":"APPLY TO RUNNING HARDWARE",
"OPEN HARDWARE SOURCE":"OPEN HARDWARE SOURCE","BUILD HARDWARE":"BUILD HARDWARE","RESTART REAL ROBOT + VERIFY":"RESTART REAL ROBOT + VERIFY",
"INTEGRATED BUILD TERMINAL":"INTEGRATED BUILD TERMINAL","CONTINUE ANYWAY":"CONTINUE ANYWAY","RETRY CHECKS":"RETRY CHECKS",
"PROCESS SCAN":"PROCESS SCAN","SESSION CLEANUP":"SESSION CLEANUP","ROS 2 DAEMON":"ROS 2 DAEMON","FINAL VERIFY":"FINAL VERIFY",
"Device status is being checked. Please try again shortly.":"Device status is being checked. Please try again shortly.",
"Automatically connecting CAN...":"Automatically connecting CAN...","Retrying CAN connection...":"Retrying CAN connection...",
"USB inspection error:":"USB inspection error:","CAN connection setup error:":"CAN connection execution error:",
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
"Device status is being checked. Please try again shortly.":"Device status is being checked. Please try again shortly.",
"Automatically connecting CAN...":"Automatically connecting CAN...","Retrying CAN connection...":"Retrying CAN connection...",
"USB inspection error:":"USB inspection error:","CAN connection setup error:":"CAN connection execution error:"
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
"USB inspection error:":"USB 检查错误：","CAN connection setup error:":"CAN 连接执行错误：",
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
"Device status is being checked. Please try again shortly.":"Device status is being checked. Please try again shortly.",
"Automatically connecting CAN...":"Automatically connecting CAN...","Retrying CAN connection...":"Retrying CAN connection...",
"USB inspection error:":"USB inspection error:","CAN connection setup error:":"CAN connection execution error:",
"2 PEAK adapters are required, but only":"2 PEAK adapters are required, but only",
" detected.":" detected.",
"Check the USB connection; automatic reconnection will be attempted.":"Check the USB connection; automatic reconnection will be attempted.",
"Reconnect the USB adapter; recovery will resume automatically.":"The connection will recover automatically after the USB adapter is reconnected.",
"Press RETRY CONNECTION.":"Press RETRY CONNECTION.",
"Automatic reconnection will be attempted.":"Automatic reconnection will be attempted.",
"Checking USB devices. Please wait.":"Checking USB devices. Please wait.",
"Administrator authorization was cancelled or failed.":"Administrator authorization was cancelled or failed."
});

ZH.update({
"USB connection error:":"USB 连接错误：",
"2 PEAK adapters are required, but only":"需要 2 个 PEAK 适配器，但目前仅检测到",
" detected.":"个。",
"Check the USB connection; automatic reconnection will be attempted.":"请检查 USB 连接，系统将自动重试连接。",
"Reconnect the USB adapter; recovery will resume automatically.":"重新连接 USB 后，系统将自动恢复。",
"CAN communication error:":"CAN 通信错误：",
"Administrator authorization was cancelled or failed. Press RETRY CONNECTION.":"管理员授权已取消或失败。请点击“重新连接”。",
"Automatic reconnection will be attempted.":"系统将尝试自动重新连接。",
"Checking USB devices. Please wait.":"正在检查 USB 设备，请稍候。",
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

ZH.update({
"USB OK —":"USB 正常 —","USB CONNECTION ERROR —":"USB 连接错误 —","PEAK ADAPTERS":"PEAK 适配器",
"DETECTED":"已检测到","CAN LINK UP":"CAN 已连接","NOT CONNECTED":"未连接",
"USB DETECTED — CAN NOT CONFIGURED":"已检测到 USB — CAN 尚未配置",
"CLASSIC CAN":"标准 CAN","LOWER_UP":"物理链路已启用","BITRATE":"波特率",
"STATE":"状态","TX ERR":"发送错误","RX ERR":"接收错误","KIND":"类型","UP":"已启用",
"UNKNOWN":"未知","USB CHECK FAILED":"USB 检查失败","WAITING FOR CONNECTION":"等待连接",
"USB DETECTION ERROR":"USB 检测错误","USB HARDWARE CHECK":"USB 硬件检查",
"ROS2: STANDBY":"ROS 2：待机","CAN0: MONITORED IN DEVICE PAGE":"CAN0：在设备页面监控",
"CAN1: MONITORED IN DEVICE PAGE":"CAN1：在设备页面监控",
"LEFT ARM: STANDBY":"左臂：待机","RIGHT ARM: STANDBY":"右臂：待机",
"SIMULATION ENVIRONMENT":"仿真环境","REAL ROBOT ENVIRONMENT":"真实机器人环境",
"Launch the bimanual MoveIt 2 simulation without connecting to real motors.":"启动双臂 MoveIt 2 仿真，不连接真实电机。",
"Launch bimanual MoveIt 2 with the CAN 2.0 hardware interface.":"通过 CAN 2.0 硬件接口启动双臂 MoveIt 2。",
"Launch the left-arm MoveIt Servo interface using left_servo.launch.py.":"使用 left_servo.launch.py 启动左臂 MoveIt Servo 接口。",
"CSV SERVO PLAYER":"CSV 伺服轨迹执行器",
"Run openarmx_csv_servo_player.py in preview mode or send its trajectory to the real robot.":"以预览模式运行 openarmx_csv_servo_player.py，或将轨迹发送到真实机器人。",
"SELECT PYTHON FILE":"选择 Python 文件","RUN SELECTED FILE":"运行所选文件",
"EXECUTE ON ROBOT":"在机器人上执行","BACK HOME — LEFT ARM":"左臂返回原点",
"STOP SIMULATION":"停止仿真","STOP REAL ROBOT":"停止真实机器人","STOP LEFT SERVO":"停止左臂伺服",
"START SIMULATION":"启动仿真","START REAL ROBOT":"启动真实机器人","START LEFT SERVO":"启动左臂伺服",
"STATUS: STANDBY":"状态：待机","BACK HOME: STANDBY":"返回原点：待机",
"PROCESS TERMINALS  /  LIVE OUTPUT":"进程终端  /  实时输出","REAL ROBOT":"真实机器人",
"SIMULATION":"仿真","LEFT SERVO":"左臂伺服","CONTROL / CSV PLAYER":"控制 / CSV 执行器",
"Joint limit margin":"关节限位裕量","Limit replan attempts":"限位重新规划次数",
"Position tolerance":"位置容差","Orientation tolerance":"姿态容差","Servo rate":"伺服频率",
"Servo linear gain":"伺服线性增益","Servo angular gain":"伺服角度增益",
"Maximum linear speed":"最大线速度","Maximum angular speed":"最大角速度",
"Cartesian max step":"笛卡尔最大步长","Cartesian min fraction":"笛卡尔最小比例",
"Maximum CSV jump":"CSV 最大跳跃距离","Maximum correction time":"最大修正时间",
"Maximum linear acceleration":"最大线加速度","Maximum angular acceleration":"最大角加速度",
"Servo log period":"伺服日志周期","Command TF cache period":"命令 TF 缓存周期",
"Maximum feedback age":"最大反馈时长","JOINT":"关节","PHYSICAL LOWER":"物理下限",
"PHYSICAL UPPER":"物理上限","Save":"保存","Cancel":"取消","OK":"确定","Close":"关闭",
"Apply":"应用","Yes":"是","No":"否","Discard":"放弃","Restore Defaults":"恢复默认值",
"Confirm Player Configuration Changes":"确认轨迹执行器配置更改",
"You are about to save these Player settings to the JSON configuration file.":"即将把这些轨迹执行器设置保存到 JSON 配置文件。",
"Incorrect values can change robot motion, speed, tolerance, or joint-limit behavior on the next launch.":"错误的数值可能在下次启动时改变机器人运动、速度、容差或关节限位行为。",
"Have you checked every value and do you want to save these changes?":"您是否已检查所有数值，并确认保存这些更改？",
"Select Python Program":"选择 Python 程序","Python files (*.py)":"Python 文件 (*.py)",
"All files (*)":"所有文件 (*)","Process output will appear here...":"进程输出将显示在此处。",
"ROS 2: STANDBY":"ROS 2：待机"
});

EN.update({
"USB inspection error:":"USB inspection error:","CAN connection setup error:":"CAN connection setup error:",
"USB connection error:":"USB connection error:","CAN communication error:":"CAN communication error:",
"Automatic reconnection will be attempted.":"Automatic reconnection will be attempted.",
"Check the USB connection; automatic reconnection will be attempted.":"Check the USB connection; automatic reconnection will be attempted.",
"Reconnect the USB adapter; recovery will resume automatically.":"The connection will recover automatically after reconnecting the USB adapters.",
" detected.":" detected.","2 PEAK adapters are required, but only":"2 PEAK adapters are required, but only",
"Administrator authorization was cancelled or failed.":"Administrator authorization was cancelled or failed.",
"Press RETRY CONNECTION.":"Press RETRY CONNECTION.",
"Checking USB devices. Please wait.":"Checking USB devices. Please wait.",
"Device status is being checked. Please try again shortly.":"Device status is being checked. Please try again shortly.",
"Automatically connecting CAN...":"Automatically connecting CAN...","Retrying CAN connection...":"Retrying CAN connection..."
});

ZH.update({
"REAL ROBOT START":"启动真实机器人","PYTHON PROGRAM EXECUTION":"Python 程序执行",
"CSV Servo Player Is Running":"CSV 伺服执行器正在运行",
"Stop the CSV Servo Player before sending the arm home.":"发送机械臂返回原点命令前，请先停止 CSV 伺服执行器。",
"RETURN LEFT ARM TO HOME":"使左臂返回原点",
"This command will move the REAL LEFT ARM using backhome.py.":"此命令将通过 backhome.py 移动真实左臂。",
"Command: python3 backhome.py --arm left --duration 5":"命令：python3 backhome.py --arm left --duration 5",
"Make sure the robot workspace is clear and it is safe to move.":"请确认机器人工作区域畅通，并确保移动安全。",
"Continue?":"是否继续？","Select Python Program":"选择 Python 程序",
"Invalid Python Program":"Python 程序无效","Please select an existing .py file.":"请选择一个已存在的 .py 文件。",
"The selected file must have a .py extension.":"所选文件必须使用 .py 扩展名。",
"Python Program Not Found":"未找到 Python 程序","Cannot find selected Python program:":"找不到所选 Python 程序：",
"Cannot Verify CSV Player":"无法验证 CSV 执行器","Cannot read selected player source:":"无法读取所选执行器源文件：",
"CSV Player Requires STOP & HOLD Update":"CSV 执行器需要更新 STOP & HOLD 功能",
"Real execution of the original CSV Servo Player is blocked ":"原始 CSV 伺服执行器的真实执行已被阻止，",
"because its source does not contain the expected controlled ":"因为其源文件不包含预期的受控",
"trajectory-cancellation and SIGINT handling.":"轨迹取消和 SIGINT 处理逻辑。",
"The selected Python program will be executed.":"即将执行所选 Python 程序。",
"If this program commands the real robot, the robot may move.":"如果此程序控制真实机器人，机器人可能会移动。",
"STOP & HOLD sends SIGINT to the managed process group.":"STOP & HOLD 会向受管理的进程组发送 SIGINT。",
"A selected custom script must implement its own safe ":"所选自定义脚本必须自行实现安全的",
"SIGINT / trajectory-cancellation handling; the Control ":"SIGINT / 轨迹取消处理；控制站",
"Station cannot guarantee that an arbitrary script will ":"无法保证任意脚本都能安全地",
"stop the robot safely.":"停止机器人。",
"Confirm the robot workspace is clear. Continue?":"请确认机器人工作区域畅通。是否继续？",
"This will start MoveIt 2 with the real robot CAN hardware interface.":"此操作将通过真实机器人 CAN 硬件接口启动 MoveIt 2。",
"Make sure the robot area is clear and both CAN interfaces are correctly connected.":"请确认机器人区域畅通，且两个 CAN 接口均已正确连接。",
"Do you want to continue?":"是否继续？",
"Confirm Player Configuration Changes":"确认轨迹执行器配置更改",
"You are about to save these Player settings to the JSON configuration file.":"即将把这些轨迹执行器设置保存到 JSON 配置文件。",
"Incorrect values can change robot motion, speed, tolerance, or joint-limit ":"错误的数值可能改变机器人运动、速度、容差或关节限位",
"behavior on the next launch.":"行为。",
"Have you checked every value and do you want to save these changes?":"您是否已检查所有数值，并确认保存这些更改？",
"Select Python Program":"选择 Python 程序","Python files (*.py);;All files (*)":"Python 文件 (*.py);;所有文件 (*)",
"SHUT DOWN OPENARMX CONTROL STATION":"关闭 OPENARMX 控制站",
"Closing the Control Station will stop all jobs launched by this application, ":"关闭控制站将停止此应用程序启动的所有任务，",
"including their ROS 2 process groups and embedded terminal sessions.":"包括其 ROS 2 进程组和嵌入式终端会话。",
"Active jobs:":"正在运行的任务：","Continue with complete shutdown?":"是否继续完全关闭？",
"SHUTDOWN INCOMPLETE":"关闭未完成",
"Some ROS 2/RViz processes could not be confirmed stopped. The Control Station will remain open.":"无法确认部分 ROS 2/RViz 进程已停止。控制站将保持打开。",
"A shutdown step failed. The Control Station will remain open so you can inspect the issue.":"关闭步骤失败。控制站将保持打开，以便检查问题。",
"All ROS/RViz services are stopped. Control Station is closing.":"所有 ROS/RViz 服务均已停止。控制站正在关闭。",
"FINAL CHECK: PASS — no ROS 2 or RViz processes remain.":"最终检查：通过 — 没有剩余 ROS 2 或 RViz 进程。",
"Exit code:":"退出代码：","No such device":"设备不存在","Cannot find device":"找不到设备",
"Operation not permitted":"操作不允许","Permission denied":"权限被拒绝",
"command not found":"找不到命令","No such file or directory":"文件或目录不存在",
"Connection timed out":"连接超时","Input/output error":"输入/输出错误"
});

ZH.update({
"lsusb command not found (install usbutils)":"找不到 lsusb 命令（请安装 usbutils）",
"ip command not found":"找不到 ip 命令",
"interface not found":"接口不存在","empty ip link JSON response":"ip link JSON 响应为空",
"cannot inspect CAN interface:":"无法检查 CAN 接口：",
"USB detection error":"USB 检测错误","CAN connection setup error":"CAN 连接配置错误",
"CAN not ready":"CAN 尚未就绪","USB CONNECTION ERROR":"USB 连接错误",
"USB OK":"USB 正常","RECONNECTING...":"正在重新连接...",
"CHECKING USB ADAPTERS AND CAN INTERFACES...":"正在检查 USB 适配器和 CAN 接口...",
"CONNECTED — BOTH PEAK ADAPTERS AND CAN0/CAN1 READY":"已连接 — 两个 PEAK 适配器及 CAN0/CAN1 均已就绪",
"STATUS: OPENING TERMINAL...":"状态：正在打开终端...",
"STATUS: EXITED":"状态：已退出","STATUS: PROCESS LAUNCH ERROR":"状态：进程启动错误",
"STATUS: VERIFYING PROCESS GROUP EXIT...":"状态：正在验证进程组退出...",
"STATUS: CHECKING REMAINING ROS PROCESSES...":"状态：正在检查剩余 ROS 进程...",
"STATUS: STOPPED — PROCESS GROUP CLEANED":"状态：已停止 — 进程组已清理",
"STATUS: STOP REQUEST PENDING — VERIFY ROBOT":"状态：停止请求待处理 — 请确认机器人状态",
"STATUS: GRACEFUL SHUTDOWN REQUESTED":"状态：已请求正常关闭",
"STATUS: PROCESS ID NOT AVAILABLE — RETRY STOP":"状态：无法获取进程 ID — 请重试停止",
"STATUS: STOP & HOLD — WAITING FOR MOVEIT / SERVO":"状态：停止并保持 — 正在等待 MoveIt / Servo",
"STATUS: PROGRAM NOT FOUND":"状态：程序不存在",
"STATUS: DIRECTORY NOT FOUND":"状态：目录不存在",
"STATUS: INVALID LAUNCH CONFIGURATION":"状态：启动配置无效",
"STATUS: SCRIPT NOT FOUND":"状态：启动脚本不存在",
"STATUS: HARDWARE BUILD FAILED — CHECK LOG":"状态：硬件编译失败 — 请检查日志",
"STATUS: BUILD SUCCESS — RESTART REAL ROBOT TO LOAD COMPILED DEFAULTS":"状态：编译成功 — 请重启真实机器人以加载编译后的默认值",
"STATUS: COLCON BUILD RUNNING — SEE INTEGRATED BUILD TERMINAL":"状态：Colcon 正在编译 — 请查看集成编译终端",
"STATUS: REAL ROBOT RESTARTING — RUNTIME VERIFY SCHEDULED":"状态：真实机器人正在重启 — 已安排运行时验证",
"STATUS: HARDWARE SOURCE OPENED — EDIT KP/KD DEFAULT ARRAYS, SAVE, THEN BUILD":"状态：已打开硬件源文件 — 编辑 KP/KD 默认数组，保存后编译",
"STATUS: RUNTIME KP/KD READBACK SUCCESSFUL — ROS PARAMETER STORE":"状态：运行时 KP/KD 读取成功 — ROS 参数存储",
"STATUS: RUNTIME READ FAILED — CHECK REAL ROBOT / ROS DOMAIN":"状态：运行时读取失败 — 请检查真实机器人 / ROS 域",
"STATUS: APPLIED + VERIFIED — 28 ROS PARAMETERS READ BACK (MIT MODE REQUIRED)":"状态：已应用并验证 — 已回读 28 个 ROS 参数（需要 MIT 模式）",
"STATUS: APPLY / VERIFICATION FAILED":"状态：应用 / 验证失败",
"STATUS: CONFIGURATION BACKED UP":"状态：配置已备份",
"STATUS: BACKUP LOADED INTO EDITOR":"状态：备份已载入编辑器",
"STATUS: HARDWARE BUILD FAILED / CANCELLED":"状态：硬件编译失败 / 已取消",
"STATUS: BUILD TERMINAL ERROR —":"状态：编译终端错误 —",
"STATUS: CSV PLAYER IS NOT RUNNING":"状态：CSV 执行器未运行",
"STATUS: UPDATE CSV PLAYER FOR SAFE STOP":"状态：请更新 CSV 执行器以支持安全停止",
"STATUS: NOT RUNNING":"状态：未运行",
"STATUS: BACK HOME: STANDBY":"状态：返回原点待机",
"STATUS: BACK HOME":"状态：返回原点"
});

ZH.update({
"MOTOR CALIBRATION":"电机标定","BACK HOME LEFT ARM":"左臂返回原点",
"ROBOT CONTROL PAGE READY — four independent process terminals enabled (REAL ROBOT selected by default).":"机器人控制页面就绪 — 已启用四个独立进程终端（默认选择真实机器人）。",
"PARAMETERS PAGE READY. Simulation configuration is intentionally not provided.":"参数页面就绪。此处有意不提供仿真参数配置。",
"Runtime readback confirms ROS parameter values, not a separate motor-firmware gain feedback.":"运行时回读确认的是 ROS 参数值，并非单独的电机固件增益反馈。",
"Verified private process group registered:":"已验证并注册独立进程组：",
"ERROR: could not verify a private process group after 2 seconds; ":"错误：2 秒后仍无法验证独立进程组；",
"automatic group signalling is disabled for this launch.":"此启动任务已禁用自动进程组信号。",
"Previous session is still shutting down; wait before restarting.":"上一个会话仍在关闭，请等待后再重新启动。",
"Started ":"已启动：","inside the integrated terminal.":"（集成终端内）。",
"Managed command finished:":"受管理的命令已结束：","Shutdown sequence complete.":"关闭流程已完成。",
"Launcher exited but child processes remain; terminating the group.":"启动器已退出，但仍有子进程；正在终止该进程组。",
"EXTERNAL TERMINAL PROCESS ERROR:":"外部终端进程错误：",
"WARNING: process group ":"警告：进程组 "," remains after shutdown escalation.":"在升级关闭操作后仍然存在。",
"Repeated STOP & HOLD signal sent.":"已再次发送 STOP & HOLD 信号。",
"Selected Python program:":"已选择 Python 程序：",
"Backup created:":"已创建备份：","Loaded backup into editor:":"已将备份载入编辑器：",
"Read back all 28 arm KP/KD parameters from both hardware parameter nodes.":"已从两个硬件参数节点读取全部 28 个机械臂 KP/KD 参数。",
"All 28 runtime KP/KD parameters were set and read back successfully.":"全部 28 个运行时 KP/KD 参数均已成功设置并回读。",
"Runtime read error:":"运行时读取错误：","Apply error:":"应用错误：",
"Hardware source:":"硬件源文件：","Pre-build source backup:":"编译前源文件备份：",
"Gracefully stopped:":"已正常停止：","Colcon build started in the integrated terminal.":"已在集成终端中启动 Colcon 编译。",
"Hardware build terminal exited with code ":"硬件编译终端已退出，退出代码：",
"Real Robot launch requested. Waiting 25 seconds before ROS parameter readback.":"已请求启动真实机器人。将在 25 秒后读取 ROS 参数。",
"Real Robot restart was cancelled or could not be started.":"真实机器人重启已取消或无法启动。",
"Opened hardware source in the default editor:":"已在默认编辑器中打开硬件源文件：",
"OPEN SOURCE ERROR:":"打开源文件错误：","BUILD ERROR:":"编译错误：",
"CAN SETUP":"CAN 配置","MOTOR MANAGER":"电机管理器",
"Motor calibration dashboard is already running.":"电机标定面板已在运行。",
"Motor Manager is already running.":"电机管理器已在运行。",
"Motor calibration dashboard launched as a managed child process (PID ":"电机标定面板已作为受管理的子进程启动（PID ",
"Motor Manager launched as a managed child process (PID ":"电机管理器已作为受管理的子进程启动（PID ",
"ERROR launching motor calibration dashboard:":"启动电机标定面板时发生错误：",
"ERROR launching Motor Manager:":"启动电机管理器时发生错误：",
"ERROR: motor_calibration.py was not found.":"错误：未找到 motor_calibration.py。",
"ERROR: GUI_MultiRobot.py not found:":"错误：未找到 GUI_MultiRobot.py：",
"USB inspection error:":"USB 检查错误：","CAN connection setup error:":"CAN 连接配置错误："
});
EN.update({
"USB inspection error:":"USB inspection error:","CAN connection setup error:":"CAN connection setup error:",
"USB connection error:":"USB connection error:","CAN communication error:":"CAN communication error:",
"Automatic reconnection will be attempted.":"Automatic reconnection will be attempted.",
"Check the USB connection; automatic reconnection will be attempted.":"Check the USB connection; automatic reconnection will be attempted.",
"Reconnect the USB adapter; recovery will resume automatically.":"The connection will recover automatically after reconnecting the USB adapters.",
"2 PEAK adapters are required, but only":"2 PEAK adapters are required, but only",
" detected.":" detected.",
"Administrator authorization was cancelled or failed.":"Administrator authorization was cancelled or failed.",
"Press RETRY CONNECTION.":"Press RETRY CONNECTION.",
"Checking USB devices. Please wait.":"Checking USB devices. Please wait."
});

ZH.update({
"CONNECTION STATUS":"连接状态",
"DUAL-CAN FD ADAPTER":"双通道 CAN-FD 适配器",
"1 USB CONNECTION  →  2 CAN CHANNELS":"1 个 USB 接口  →  2 路 CAN",
"USB CONNECTED":"USB 已连接",
"USB NOT CONNECTED":"USB 未连接",
"USB CHECK ERROR":"USB 检查错误",
"CAN0 CONNECTED":"CAN0 已连接",
"CAN1 CONNECTED":"CAN1 已连接",
"CAN0 NOT CONNECTED":"CAN0 未连接",
"CAN1 NOT CONNECTED":"CAN1 未连接",
"WAITING FOR USB":"等待 USB 连接",
"CONNECTING...":"正在连接...",
"ALL CONNECTIONS READY":"全部连接正常",
"CAN CONNECTION PROBLEM":"CAN 连接异常",
"CHECK CONNECTION":"请检查连接",
"CHECKING CONNECTION...":"正在检查连接...",
"CONNECTION CONTROL":"连接控制",
"RIGHT ARM":"右臂",
"LEFT ARM":"左臂"
})

EN.update({
"CONNECTION STATUS":"CONNECTION STATUS",
"DUAL-CAN FD ADAPTER":"DUAL-CAN FD ADAPTER",
"1 USB CONNECTION  →  2 CAN CHANNELS":"1 USB CONNECTION  →  2 CAN CHANNELS",
"USB CONNECTED":"USB CONNECTED",
"USB NOT CONNECTED":"USB NOT CONNECTED",
"USB CHECK ERROR":"USB CHECK ERROR",
"CAN0 CONNECTED":"CAN0 CONNECTED",
"CAN1 CONNECTED":"CAN1 CONNECTED",
"CAN0 NOT CONNECTED":"CAN0 NOT CONNECTED",
"CAN1 NOT CONNECTED":"CAN1 NOT CONNECTED",
"WAITING FOR USB":"WAITING FOR USB",
"CONNECTING...":"CONNECTING...",
"ALL CONNECTIONS READY":"ALL CONNECTIONS READY",
"CAN CONNECTION PROBLEM":"CAN CONNECTION PROBLEM",
"CHECK CONNECTION":"CHECK CONNECTION",
"CHECKING CONNECTION...":"CHECKING CONNECTION...",
"CONNECTION CONTROL":"CONNECTION CONTROL"
})

ZH.update({"CAN0  ·  RIGHT ARM":"CAN0  ·  右臂","CAN1  ·  LEFT ARM":"CAN1  ·  左臂","CONNECTION STATUS":"连接状态","DUAL-CAN FD ADAPTER":"双通道 CAN-FD 适配器","1 USB CONNECTION  →  2 CAN CHANNELS":"1 个 USB 接口  →  2 路 CAN","USB CONNECTED":"USB 已连接","USB NOT CONNECTED":"USB 未连接","USB CHECK ERROR":"USB 检查错误","CAN0 CONNECTED":"CAN0 已连接","CAN1 CONNECTED":"CAN1 已连接","CAN0 NOT CONNECTED":"CAN0 未连接","CAN1 NOT CONNECTED":"CAN1 未连接","WAITING FOR USB":"等待 USB 连接","CONNECTING...":"正在连接...","ALL CONNECTIONS READY":"全部连接正常","CAN CONNECTION PROBLEM":"CAN 连接异常","CHECK CONNECTION":"请检查连接","CHECKING CONNECTION...":"正在检查连接...","CONNECTION CONTROL":"连接控制","CHECKING...":"正在检查...","PEAK PCAN-USB FD":"PEAK PCAN-USB FD"})
EN.update({"CONNECTION STATUS":"CONNECTION STATUS","DUAL-CAN FD ADAPTER":"DUAL-CAN FD ADAPTER","1 USB CONNECTION  →  2 CAN CHANNELS":"1 USB CONNECTION  →  2 CAN CHANNELS","USB CONNECTED":"USB CONNECTED","USB NOT CONNECTED":"USB NOT CONNECTED","USB CHECK ERROR":"USB CHECK ERROR","CAN0 CONNECTED":"CAN0 CONNECTED","CAN1 CONNECTED":"CAN1 CONNECTED","CAN0 NOT CONNECTED":"CAN0 NOT CONNECTED","CAN1 NOT CONNECTED":"CAN1 NOT CONNECTED","WAITING FOR USB":"WAITING FOR USB","CONNECTING...":"CONNECTING...","ALL CONNECTIONS READY":"ALL CONNECTIONS READY","CAN CONNECTION PROBLEM":"CAN CONNECTION PROBLEM","CHECK CONNECTION":"CHECK CONNECTION","CHECKING CONNECTION...":"CHECKING CONNECTION...","CONNECTION CONTROL":"CONNECTION CONTROL","CHECKING...":"CHECKING..."})

def get_language():
    value = _SETTINGS.value("language", "zh", type=str)
    return value if value in ("zh", "en") else "zh"

ZH.update({"USB inspection error:":"USB 检查错误：","USB connection error:":"USB 连接错误：","CAN communication error:":"CAN 通信错误：","CAN connection setup error:":"CAN 连接配置错误：","Administrator authorization was cancelled or failed.":"管理员授权已取消或失败。","Administrator authorization was cancelled or the authorization service is unavailable.":"管理员授权已取消，或授权服务不可用。","Check the authorization setup, then press RETRY CONNECTION.":"请检查授权设置，然后点击“重新连接”。","Device status is being checked. Please try again shortly.":"正在检查设备状态，请稍后重试。","Checking USB devices. Please wait.":"正在检查 USB 设备，请稍候。","Reconnect the USB adapter; recovery will resume automatically.":"重新连接 USB 适配器后，系统将自动恢复。","Automatically connecting CAN...":"正在自动连接 CAN...","Retrying CAN connection...":"正在重新连接 CAN...","Automatic reconnection will be attempted.":"系统将尝试自动重新连接。","CAN configuration commands completed. Verifying actual link state.":"CAN 配置命令已完成，正在验证实际链路状态。","CAN connection process error:":"CAN 连接进程错误：","Preparing automatic retry.":"正在准备自动重试。"})
EN.update({"USB inspection error:":"USB inspection error:","USB connection error:":"USB connection error:","CAN communication error:":"CAN communication error:","CAN connection setup error:":"CAN connection setup error:","Administrator authorization was cancelled or failed.":"Administrator authorization was cancelled or failed.","Administrator authorization was cancelled or the authorization service is unavailable.":"Administrator authorization was cancelled or the authorization service is unavailable.","Check the authorization setup, then press RETRY CONNECTION.":"Check the authorization setup, then press RETRY CONNECTION.","Device status is being checked. Please try again shortly.":"Device status is being checked. Please try again shortly.","Checking USB devices. Please wait.":"Checking USB devices. Please wait.","Reconnect the USB adapter; recovery will resume automatically.":"Reconnect the USB adapter; recovery will resume automatically.","Automatically connecting CAN...":"Automatically connecting CAN...","Retrying CAN connection...":"Retrying CAN connection...","Automatic reconnection will be attempted.":"Automatic reconnection will be attempted.","CAN configuration commands completed. Verifying actual link state.":"CAN configuration commands completed. Verifying actual link state.","CAN connection process error:":"CAN connection process error:","Preparing automatic retry.":"Preparing automatic retry."})

def current_language():
    return _LANGUAGE


ZH.update({
    "04  PAINTING WORK": "04  喷涂作业",
    "WORKFLOW CONTROL": "作业控制",
    "OPEN PROFILE": "打开喷枪配置",
    "NO PROFILE LOADED": "尚未加载喷枪配置",
    "LOAD CSV PATH": "加载 CSV 轨迹",
    "NO CSV LOADED": "尚未加载 CSV 轨迹",
    "3D PATH VIEW": "3D 轨迹视图",
    "3D VIEWPORT IS RESERVED FOR THE TRAJECTORY PREVIEW.": "3D 视图区域预留用于轨迹预览。",
    "CAMERA VIEW": "相机视图",
    "CAMERA FEED WILL APPEAR HERE.": "相机画面将在此处显示。",
    "PAINT CONTROL": "喷涂控制",
    "PAINTING READY": "喷涂就绪",
    "START PAINTING": "开始喷涂",
    "STOP PAINTING": "停止喷涂",
    "ACTIVE PROFILE": "当前配置",
    "PROFILE LOADED": "已加载配置",
    "CSV LOADED": "已加载 CSV",
    "WAYPOINTS": "轨迹点",
    "GROUPS": "分组",
    "Profile must contain an active profile and a profiles list.": "配置文件必须包含 active_profile 和 profiles 列表。",
    "Selected profile was not found in the profile list.": "配置文件中找不到当前选中的配置。",
    "CSV group has a waypoint jump greater than 0.50 m.": "CSV 分组内轨迹点间距超过 0.50 米。",
    "CSV contains no waypoints.": "CSV 文件中没有轨迹点。",
    "Each group needs at least 2 waypoints.": "每个分组至少需要 2 个轨迹点。",
    "Missing CSV columns:": "缺少 CSV 列：",
    "Profile file invalid": "配置文件无效",
    "Could not load profile:": "无法加载配置：",
    "CSV FILE INVALID": "CSV 文件无效",
    "Could not load CSV:": "无法加载 CSV：",
    "CSV PATH REQUIRED": "需要 CSV 轨迹",
    "Load a CSV trajectory before starting painting.": "开始喷涂前，请先加载 CSV 轨迹文件。",
    "ROBOT ENVIRONMENT REQUIRED": "需要机器人运行环境",
    "Start the simulation or real robot environment first.": "请先启动仿真或真实机器人环境。",
    "PAINT PROGRAM NOT FOUND": "未找到喷涂程序",
    "REAL ROBOT START": "启动真实机器人",
    "Start the real robot MoveIt environment? Confirm the robot workspace is clear.": "是否启动真实机器人 MoveIt 环境？请先确认机械臂工作空间安全。",
    "PAINTING IS RUNNING": "喷涂任务正在运行",
    "Stop painting before stopping the robot environment.": "停止机器人运行环境前，请先停止喷涂任务。",
    "Private process group could not be verified; refusing to signal unrelated processes.": "无法验证独立进程组；拒绝向无关进程发送信号。",
    "Process group still running after forced stop. Retry STOP.": "强制停止后进程组仍在运行。请重试停止。",
    "PAINTING WORK PAGE READY": "喷涂作业页面已就绪",
    "PAINTING WORK ENVIRONMENT": "喷涂作业运行环境",
    "CSV TCP PAINTING": "CSV TCP 喷涂任务"
});
EN.update({
    "04  PAINTING WORK": "04  PAINTING WORK",
    "WORKFLOW CONTROL": "WORKFLOW CONTROL",
    "OPEN PROFILE": "OPEN PROFILE",
    "NO PROFILE LOADED": "NO PROFILE LOADED",
    "LOAD CSV PATH": "LOAD CSV PATH",
    "NO CSV LOADED": "NO CSV LOADED",
    "3D PATH VIEW": "3D PATH VIEW",
    "3D VIEWPORT IS RESERVED FOR THE TRAJECTORY PREVIEW.": "3D VIEWPORT IS RESERVED FOR THE TRAJECTORY PREVIEW.",
    "CAMERA VIEW": "CAMERA VIEW",
    "CAMERA FEED WILL APPEAR HERE.": "CAMERA FEED WILL APPEAR HERE.",
    "PAINT CONTROL": "PAINT CONTROL",
    "PAINTING READY": "PAINTING READY",
    "START PAINTING": "START PAINTING",
    "STOP PAINTING": "STOP PAINTING",
    "ACTIVE PROFILE": "ACTIVE PROFILE",
    "PROFILE LOADED": "PROFILE LOADED",
    "CSV LOADED": "CSV LOADED",
    "WAYPOINTS": "WAYPOINTS",
    "GROUPS": "GROUPS",
    "Profile must contain an active profile and a profiles list.": "Profile must contain an active profile and a profiles list.",
    "Selected profile was not found in the profile list.": "Selected profile was not found in the profile list.",
    "CSV group has a waypoint jump greater than 0.50 m.": "CSV group has a waypoint jump greater than 0.50 m.",
    "CSV contains no waypoints.": "CSV contains no waypoints.",
    "Each group needs at least 2 waypoints.": "Each group needs at least 2 waypoints.",
    "Missing CSV columns:": "Missing CSV columns:",
    "Profile file invalid": "Profile file invalid",
    "Could not load profile:": "Could not load profile:",
    "CSV FILE INVALID": "CSV FILE INVALID",
    "Could not load CSV:": "Could not load CSV:",
    "CSV PATH REQUIRED": "CSV PATH REQUIRED",
    "Load a CSV trajectory before starting painting.": "Load a CSV trajectory before starting painting.",
    "ROBOT ENVIRONMENT REQUIRED": "ROBOT ENVIRONMENT REQUIRED",
    "Start the simulation or real robot environment first.": "Start the simulation or real robot environment first.",
    "PAINT PROGRAM NOT FOUND": "PAINT PROGRAM NOT FOUND",
    "REAL ROBOT START": "REAL ROBOT START",
    "Start the real robot MoveIt environment? Confirm the robot workspace is clear.": "Start the real robot MoveIt environment? Confirm the robot workspace is clear.",
    "PAINTING IS RUNNING": "PAINTING IS RUNNING",
    "Stop painting before stopping the robot environment.": "Stop painting before stopping the robot environment.",
    "Private process group could not be verified; refusing to signal unrelated processes.": "Private process group could not be verified; refusing to signal unrelated processes.",
    "Process group still running after forced stop. Retry STOP.": "Process group still running after forced stop. Retry STOP.",
    "PAINTING WORK PAGE READY": "PAINTING WORK PAGE READY",
    "PAINTING WORK ENVIRONMENT": "PAINTING WORK ENVIRONMENT",
    "CSV TCP PAINTING": "CSV TCP PAINTING"
});


ZH.update({
    "PROCESS OUTPUT": "进程输出",
    "PAINTING": "喷涂中",
    "STOPPING...": "正在停止...",
    "COLUMN": "列",
    "CSV file has no header.": "CSV 文件缺少表头。",
    "Invalid CSV number at row": "CSV 第",
    "Non-finite CSV number at row": "CSV 第",
    "Empty group_id at CSV row": "CSV 第",
    "Invalid zero quaternion at CSV row": "CSV 第",
    "Profile root must be a JSON object.": "配置文件顶层必须是 JSON 对象。",
    "Launch Directory Not Found": "未找到启动目录",
    "Launch Script Not Found": "未找到启动脚本"
});
EN.update({
    "PROCESS OUTPUT": "PROCESS OUTPUT",
    "PAINTING": "PAINTING",
    "STOPPING...": "STOPPING...",
    "COLUMN": "column",
    "CSV file has no header.": "CSV file has no header.",
    "Invalid CSV number at row": "Invalid CSV number at row",
    "Non-finite CSV number at row": "Non-finite CSV number at row",
    "Empty group_id at CSV row": "Empty group_id at CSV row",
    "Invalid zero quaternion at CSV row": "Invalid zero quaternion at CSV row",
    "Profile root must be a JSON object.": "Profile root must be a JSON object.",
    "Launch Directory Not Found": "Launch Directory Not Found",
    "Launch Script Not Found": "Launch Script Not Found"
});


ZH.update({
    "CSV ROW": "CSV 第",
    "EMPTY GROUP ID": "行的 group_id 为空",
    "INVALID NUMBER IN COLUMN": "行的列数值无效：",
    "NON-FINITE NUMBER IN COLUMN": "行的列数值不是有限数：",
    "INVALID QUATERNION": "行的四元数无效",
    "Stop painting before changing the robot environment.": "更改机器人运行环境前，请先停止喷涂任务。"
});
EN.update({
    "CSV ROW": "CSV row",
    "EMPTY GROUP ID": "has an empty group_id",
    "INVALID NUMBER IN COLUMN": "has an invalid number in column",
    "NON-FINITE NUMBER IN COLUMN": "has a non-finite number in column",
    "INVALID QUATERNION": "has an invalid zero quaternion",
    "Stop painting before changing the robot environment.": "Stop painting before changing the robot environment."
});


ZH.update({
    "NOZZLE": "喷嘴口径",
    "STANDOFF": "喷涂距离"
});
EN.update({
    "NOZZLE": "NOZZLE",
    "STANDOFF": "STANDOFF"
});


ZH.update({
    "ARM MODE": "机械臂模式", "LEFT ARM": "左臂", "RIGHT ARM": "右臂",
    "BOTH ARMS": "双臂", "TRAJECTORY INFORMATION": "轨迹信息",
    "TRAJECTORY FILE": "轨迹文件", "TOTAL WAYPOINTS": "轨迹点总数",
    "GROUP COUNT": "分组数量", "ESTIMATED TIME": "预计时间",
    "NO CSV LOADED": "尚未加载 CSV",
    "Selected arm program is not available yet:": "所选机械臂模式的执行程序尚未添加："
});
EN.update({
    "ARM MODE": "ARM MODE", "LEFT ARM": "LEFT ARM", "RIGHT ARM": "RIGHT ARM",
    "BOTH ARMS": "BOTH ARMS", "TRAJECTORY INFORMATION": "TRAJECTORY INFORMATION",
    "TRAJECTORY FILE": "TRAJECTORY FILE", "TOTAL WAYPOINTS": "TOTAL WAYPOINTS",
    "GROUP COUNT": "GROUP COUNT", "ESTIMATED TIME": "ESTIMATED TIME",
    "NO CSV LOADED": "NO CSV LOADED",
    "Selected arm program is not available yet:": "The execution script for this arm mode has not been added yet:"
});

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
            ("USB inspection error:", "USB 检查错误："),
            ("CAN connection setup error:", "CAN 连接执行错误："),
            ("STATUS: EXITED", "状态：已退出"),
            ("STATUS: BUILD TERMINAL ERROR —", "状态：编译终端错误 —"),
            ("STATUS: CONFIGURATION BACKED UP", "状态：配置已备份"),
            ("STATUS: BACKUP LOADED INTO EDITOR", "状态：备份已载入编辑器"),
            ("RETURN LEFT ARM TO HOME", "使左臂返回原点"),
            ("OPENARMX CSV SERVO PLAYER CONFIGURATION", "OPENARMX CSV 伺服执行器配置"),
            ("Automatically connecting CAN...", "正在自动连接 CAN..."),
            ("Retrying CAN connection...", "正在执行 CAN 重新连接..."),
            ("Device status is being checked. Please try again shortly.", "正在检查设备状态，请稍后重试。"),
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
            ("USB connection error:", "USB 连接错误："),
            ("CAN communication error:", "CAN 通信错误："),
            ("Administrator authorization was cancelled or failed.", "管理员授权已取消或失败。"),
            ("Automatic reconnection will be attempted.", "系统将尝试自动重新连接。"),
            ("Checking USB devices. Please wait.", "正在检查 USB 设备，请稍候。"),
        )
        for source, target in replacements:
            value = value.replace(source, target)
    else:
        replacements = (
            ("Device status is being checked. Please try again shortly.", "Device status is being checked. Please try again shortly."),
            ("Automatically connecting CAN...", "Automatically connecting CAN..."),
            ("Retrying CAN connection...", "Retrying CAN connection..."),
            ("USB inspection error:", "USB inspection error:"),
            ("CAN connection setup error:", "CAN connection execution error:"),
            ("USB connection error:", "USB connection error:"),
            ("CAN communication error:", "CAN communication error:"),
            ("Administrator authorization was cancelled or failed.", "Administrator authorization was cancelled or failed."),
            ("Press RETRY CONNECTION.", "Press RETRY CONNECTION."),
            ("Automatic reconnection will be attempted.", "Automatic reconnection will be attempted."),
            ("Checking USB devices. Please wait.", "Checking USB devices. Please wait."),
        )
        for source, target in replacements:
            value = value.replace(source, target)
    if _LANGUAGE == "zh":
        value = re.sub(r'Device "(can[0-9]+)" does not exist[.]', r'设备 "\1" 不存在。', value)
        value = re.sub(r"\bUP=", "已启用=", value)
        for source, target in (
            ("PEAK ADAPTERS", "PEAK 适配器"),
            ("DETECTED", "已检测到"),
            ("CLASSIC CAN", "标准 CAN"),
            ("LOWER_UP", "物理链路已启用"),
            ("BITRATE", "波特率"),
            ("STATE", "状态"),
            ("TX ERR", "发送错误"),
            ("RX ERR", "接收错误"),
            ("KIND", "类型"),
            ("UNKNOWN", "未知"),
            ("NOT CONNECTED", "未连接"),
            ("CAN LINK UP", "CAN 已连接"),
        ):
            value = value.replace(source, target)
    return value



ZH.update({
    "STOP RVIZ": "关闭 RViz",
    "START RVIZ": "启动 RViz",
})
EN.update({
    "STOP RVIZ": "STOP RVIZ",
    "START RVIZ": "START RVIZ",
})

# Painting Work controls and terminal tabs.
ZH.update({
    "RETURN TO HOME": "返回原点",
    "RETURNING HOME...": "正在返回原点...",
    "⌂ RETURN TO HOME": "⌂ 返回原点",
    "⌂ RETURNING HOME...": "⌂ 正在返回原点...",
    "▶ START PAINTING": "▶ 开始喷涂",
    "🛑 STOP PAINTING": "🛑 停止喷涂",
    "🛑 STOPPING...": "🛑 正在停止...",
    "SIMULATION / REAL ROBOT": "仿真 / 真实机器人",
    "CONTROL SCRIPTS": "控制脚本",
    "PROCESS TERMINALS": "进程终端",
})
EN.update({
    "RETURN TO HOME": "RETURN TO HOME",
    "RETURNING HOME...": "RETURNING HOME...",
    "⌂ RETURN TO HOME": "⌂ RETURN TO HOME",
    "⌂ RETURNING HOME...": "⌂ RETURNING HOME...",
    "▶ START PAINTING": "▶ START PAINTING",
    "🛑 STOP PAINTING": "🛑 STOP PAINTING",
    "🛑 STOPPING...": "🛑 STOPPING...",
    "SIMULATION / REAL ROBOT": "SIMULATION / REAL ROBOT",
    "CONTROL SCRIPTS": "CONTROL SCRIPTS",
    "PROCESS TERMINALS": "PROCESS TERMINALS",
})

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
