# -*- coding: utf-8 -*-
"""PUMA560 重力補償驗證（階段 8）：開啟重力，關節以力矩控制。

    ros2 launch puma560_gazebo dynamics.launch.py
    ros2 launch puma560_gazebo dynamics.launch.py scale:=0.8 initial_deg:="60 -30 30 40 45 -20"

只驗證靜態重力項 G(Θ)；放開手臂後沒有任何位置回授。教學模式請用 teaching.launch.py，兩者互不影響。

啟動順序：Gazebo → 手臂 → joint_state_broadcaster → 力矩控制器
    → 重力補償節點（先把手臂帶回起始姿態並靜止，再放開，見 gravity_compensation.py）
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            RegisterEventHandler)
from launch.conditions import UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from puma560_teaching_gui.launch_utils import shutdown_all


def generate_launch_description():
    desc_pkg = get_package_share_directory('puma560_description')
    gz_pkg = get_package_share_directory('puma560_gazebo')
    robot_description = ParameterValue(Command([
        'xacro ', os.path.join(desc_pkg, 'urdf', 'puma560.urdf.xacro'),
        ' use_gazebo:=true dynamics:=true',
        ' controllers_file:=', os.path.join(gz_pkg, 'config', 'dynamics_controllers.yaml'),
        ' initial_deg:="', LaunchConfiguration('initial_deg'), '"',
    ]), value_type=str)
    server_only = PythonExpression(["'-s ' if '", LaunchConfiguration('headless'), "' == 'true' else ''"])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': ['-r -v 2 ', server_only, LaunchConfiguration('world')],
                          'on_exit_shutdown': 'true'}.items())      # 關閉 Gazebo 視窗就全部結束
    clock_bridge = Node(package='ros_gz_bridge', executable='parameter_bridge',
                        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'], output='screen')
    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher',
               parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
               output='screen')
    spawn = Node(package='ros_gz_sim', executable='create',
                 arguments=['-topic', 'robot_description', '-name', 'puma560'], output='screen')
    # 把 Gazebo 相機移到手臂附近（與 teaching.launch.py 相同的位置）
    camera_req = ('pose: {position: {x: 1.0, y: -0.8, z: 1.3}, '
                  'orientation: {x: -0.1720, y: 0.0697, z: 0.9107, w: 0.3690}}')
    camera = ExecuteProcess(
        cmd=['bash', '-c',
             'for i in $(seq 1 30); do ign service -l | grep -q /gui/move_to/pose && break; '
             'sleep 1; done; sleep 2; '
             'ign service -s /gui/move_to/pose --reqtype ignition.msgs.GUICamera '
             '--reptype ignition.msgs.Boolean --timeout 5000 --req "%s"' % camera_req],
        condition=UnlessCondition(LaunchConfiguration('headless')), output='log')
    jsb = Node(package='controller_manager', executable='spawner',
               arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
               output='screen')
    effort = Node(package='controller_manager', executable='spawner',
                  arguments=['forward_effort_controller', '--controller-manager', '/controller_manager'],
                  output='screen')
    compensation = Node(
        package='puma560_teaching_gui', executable='gravity_compensation', output='screen',
        parameters=[{'scale': ParameterValue(LaunchConfiguration('scale'), value_type=float),
                     'initial_deg': ParameterValue(LaunchConfiguration('initial_deg'), value_type=str),
                     'live': ParameterValue(LaunchConfiguration('live'), value_type=bool),
                     'duration': ParameterValue(LaunchConfiguration('duration'), value_type=float),
                     'record_file': ParameterValue(LaunchConfiguration('record_file'), value_type=str)}],
        on_exit=shutdown_all('重力補償節點已結束'))

    return LaunchDescription([
        DeclareLaunchArgument('scale', default_value='1.0', description='補償比例 s：τ = s·G(Θ)'),
        DeclareLaunchArgument('initial_deg', default_value='0 -30 30 0 45 0',
                              description='六軸起始角度（度，以空白分隔）'),
        DeclareLaunchArgument('duration', default_value='0.0',
                              description='放開後記錄幾秒就結束；0 表示持續執行'),
        DeclareLaunchArgument('record_file', default_value='', description='記錄用的 CSV 路徑'),
        DeclareLaunchArgument('live', default_value='false', description='true：輸出即時關節角給教學 GUI'),
        DeclareLaunchArgument('headless', default_value='false', description='true：不開 Gazebo 視窗'),
        DeclareLaunchArgument('world', default_value=os.path.join(gz_pkg, 'worlds', 'dynamics.sdf')),
        gazebo, clock_bridge, rsp, spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb, camera])),
        RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[effort])),
        RegisterEventHandler(OnProcessExit(target_action=effort, on_exit=[compensation])),
    ])
