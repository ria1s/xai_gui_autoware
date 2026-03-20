import sys
import subprocess
import argparse
import serial
import glob
import os
import socket
import time
from common import ErrorCode, LINUX_NEW_TERMINAL_CMD, LINUX_NEW_TERMINAL_ARG
import random
import itertools

try:
    sys.path.append(glob.glob(os.path.join(sys.path[0],'carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64')))[0])
except IndexError:
    pass
import carla

def test_COM_port(port):
    try:
        ser = serial.serial_for_url(port)
    except Exception as e:
        print("Error: could not connect to COM port \"" + port + "\". Please check that the COM port url is correct, the device is connected and no other process is using the port.")
        quit(ErrorCode.COM.value)

if __name__ == '__main__':
    argparser = argparse.ArgumentParser(
        description='PASTA - CARLA')
    # NOTE: explicitly taking defaults out of the arg parser here as that will be handled by the components
    argparser.add_argument(
        '--carla_port',
        type=int,
        default=2000,
        help='TCP port of the CARLA server (default: 2000)')
    argparser.add_argument(
        '--can_port',
        type=int,
        default=3000,
        help='UDP port of the CAN UDP server (default: 3000)')
    argparser.add_argument(
        '--manual_control_port',
        type=int,
        default=3003,
        help='UDP port to send data from PASTA to the HUD (default: 3003)')
    argparser.add_argument(
       '--disable_light_state_display',
        action='store_true',
        default=False,
        help='Enables the light state display on the HUD (textual display of which lights are currently on.) Note this display lowers framerate substantially so reccomended to specify this option if not using the display. It is only helpful for cars without lights in the model. Default:Display is on.' 
    )
    argparser.add_argument(
        '--filter',
        metavar='PATTERN',
        help='actor filter (default: "vehicle.*")')
    argparser.add_argument(
        '--apply_control',
        action='store_true',
        default=False,
        help='Sends CARLA commands directly instead of going through PASTA; because of this, data_in is not started.'
    )
    argparser.add_argument(
        '-n', '--number-of-vehicles',
        metavar='N',
        default=0,
        type=int,
        help='number of vehicles (default: 0)')
    argparser.add_argument(
        '-w', '--number-of-walkers',
        metavar='W',
        default=0,
        type=int,
        help='number of walkers (default: 0)')
    argparser.add_argument(
       '--lfa6u',
        metavar='COM_URL',
        help='COM port URL for lfa6u device'
    )
    argparser.add_argument(
       '--powertrain',
        metavar='COM_URL',
        help='COM port URL for powertrain ECU'
    )
    argparser.add_argument(
       '--chassis',
        metavar='COM_URL',
        help='COM port URL for chassis ECU'
    )
    argparser.add_argument(
       '--attack_add_stealth_car',
        action='store_true',
        default=False,
        help='Creates a 2nd autopilot car on manual_control launch which will be ignored by radar/LiDAR'
    )
    argparser.add_argument(
       '--mode',
       default=1,
       choices=[0, 1,2,3,4],
       type=int,
       help='Mode to opearate in. For modes 1 and 3: PASTA controls vehicle. For 2 and 4 CARLA controls vehicle. 1&2 Use LFA6U 3&4 use RS232 cables to powertrain and chassis ECUs. In all modes communication happens to synchornize PASTA and CARLA state'
    )
    argparser.add_argument(
        '--lidar_min',
        default=90.0,
        type=float,
        help='LiDAR minimum angle (default: 90)'
    )
    argparser.add_argument(
        '--lidar_max',
        default=157.5,
        type=float,
        help='LiDAR maximum angle (default: 157.5)'
    )
    argparser.add_argument(
        '--lidar_range',
        default=60,
        type=float,
        help='LiDAR maximum range in meters (default: 60)'
    )
    argparser.add_argument(
        '--radar_hfov',
        default=35.0,
        type=float,
        help='Radar Horizontal Field of View (default: 35)'
    )
    argparser.add_argument(
        '--radar_vfov',
        default=0.0,
        type=float,
        help='Radar Vertical Field of View (default: 0)'
    )
    argparser.add_argument(
        '--radar_range',
        default=2.0,
        type=float,
        help='Radar Alert Threshold in Meters (default: 2)'
    )
    argparser.add_argument(
       '--enable_autoware',
        action='store_true',
        default=False,
        help='Controls if in autoware mode. If this option is set manual control and data in will not be started.'
    )

    args, unknown = argparser.parse_known_args()

    # check that the lfa6u is connected properly
    if args.mode == 1 or args.mode == 2:
        if not args.lfa6u:
            argparser.error('No COM device of lfa6u specified add --lfa6u with the COM port URL. Example --lfa6u COM3')
            argparser.exit()
        if args.lfa6u: # if provided make sure it works
            test_COM_port(args.lfa6u)
    elif args.mode == 3 or args.mode == 4:
        if not (args.powertrain and args.chassis):
            argparser.error('No COM device of powertrain and chassis specified add the options with a COM port URL. Example --powertrain COM3')
            argparser.exit()
        if args.powertrain == args.chassis:
            argparser.error('Same COM specified for powertrain and chassis ECUs please specify two different COM port URLs.')
            argparser.exit()
        test_COM_port(args.powertrain)
        test_COM_port(args.chassis)

    # check that can connect to carla
    try:
        client = carla.Client('127.0.0.1', args.carla_port)
        client.set_timeout(4.0)
        world = client.get_world()
    except RuntimeError as e:
        print("Error: no response from CARLA server:", e, "and also there is no firewall settings preventing the connection.")
        quit(ErrorCode.CARLA.value)

    manual_control_args = []
    spawn_npc_args      = []

    # TODO don't need the if around some of these if having a default in anyways; 
    #      added default for ports as theoretically want to do tests before opening subwindows
    # TODO don't commit this (WSL testing)
    # manual_control_args += ["--host","172.25.240.1"]
    if args.carla_port:
        manual_control_args += ['--port', str(args.carla_port)]
    if args.manual_control_port:
        manual_control_args += ['--manual_control_port', str(args.manual_control_port)]
    if args.disable_light_state_display:
        manual_control_args += ['--disable_light_state_display']
    if args.filter:
        filts = args.filter.split(",")
        filteredLibs = []
        for i in filts:
            actors = world.get_blueprint_library().filter(i)
            if actors:
                filteredLibs.append(actors)
        filteredLibs = list(itertools.chain.from_iterable(filteredLibs))
        finalLibs = []
        # remove any non vehicles and motorcycles
        for i in filteredLibs:
            try:
                numWheels = i.get_attribute("number_of_wheels")
                if numWheels.as_int() > 2:
                    finalLibs.append(i)
            except Exception as e:
                print(e)
                pass
        filteredLibs = finalLibs
        if filteredLibs == []:
            print("Error: no vehicles for filter:", args.filter, ". Please specify a less restricitve filter.")
            quit(ErrorCode.FILTER.value)

        manual_control_args += ['--filter', str(args.filter)]
    if args.apply_control:
        manual_control_args += ['--apply_control']
    if args.attack_add_stealth_car:
        manual_control_args += ['--attack_add_stealth_car']
    if args.lidar_min:
        manual_control_args += ['--lidar_min', str(args.lidar_min)]
    if args.lidar_max:
        manual_control_args += ['--lidar_max', str(args.lidar_max)]
    if args.lidar_range:
        manual_control_args += ['--lidar_range', str(args.lidar_range)]
    if args.radar_hfov:
        manual_control_args += ['--radar_hfov', str(args.radar_hfov)]
    if args.radar_vfov:
        manual_control_args += ['--radar_vfov',str(args.radar_vfov)]
    if args.radar_range:
        manual_control_args += ['--radar_range',str(args.radar_range)]

    manual_control_args += ['--mode', str(0)]

    manual_control_args += ['--send_kill_on_quit']

    modes = [0]
    if args.lfa6u:
        modes += [1,2,6]
    if args.powertrain and args.chassis:
        modes += [3,4,8]

    spawn_npc_args += ['-n',str(args.number_of_vehicles),'-w',str(args.number_of_walkers)]

    manual_control_final = [sys.executable, os.path.join(sys.path[0], "manual_control.py") ] + manual_control_args
    spawn_npc_final      = [sys.executable, os.path.join(sys.path[0], "spawn_npc.py")      ] + spawn_npc_args     

    if not args.enable_autoware:
        print("Launching manual control: ")
        print(str(manual_control_final))
        subprocess.Popen([LINUX_NEW_TERMINAL_CMD, LINUX_NEW_TERMINAL_ARG] + manual_control_final,stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, close_fds=True)

    #if args.number_of_vehicles > 0 or args.number_of_walkers > 0:
    #    print("Launching spawn npc: ")
    #    print(str(spawn_npc_final))
    #    subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '--hold', LINUX_NEW_TERMINAL_ARG] + spawn_npc_final,stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, close_fds=True)
    #    print("why isn't this working here")
