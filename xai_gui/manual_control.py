#!/usr/bin/env python

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

# Allows controlling a vehicle with a keyboard. For a simpler and more
# documented example, please take a look at tutorial.py.

"""
Welcome to CARLA manual control.

Use ARROWS or WASD keys for control. Note some controls like throttle or break are disabled when PASTA controls the vehicle (mode 1 or 3)

    W            : throttle
    S            : brake
    A/D          : steer left/right
    Space        : toggle hand-brake
    P            : toggle autopilot by changing mode (2<->6 or 4<->8)
    O            : set new autopilot goal
    [            : toggle display autopilot waypoints
    M            : toggle manual transmission
    ,/.          : gear up/down

    V            : toggle HUD display between PASTA and CARLA data source (defaults PASTA)
    K            : toggle between keyboard and controller mode (default controller if one is detected at startup)

    L            : toggle next light type
    SHIFT + L    : toggle high beam
    Z/X          : toggle right/left blinker
    I            : toggle interior light

    TAB          : change sensor position
    ` or N       : next sensor
    G            : toggle radar visualization (only LiDAR or radar not both)
    if radar is on:
      1          : Decrease points by 100                (SHIFT + 1 Increases by 100)
      2          : Decrease horizontal FoV by 1 degree   (SHIFT + 2 Increases by 1)
      3          : Decrease vertical   FoV by 1 degree   (SHIFT + 3 Increases by 1)
      4          : Decrease min dist sliding window size (SHIFT + 4 Increases by 100)
    SHIFT + G    : toggle LiDAR visualization (only LiDAR or radar not both)
    if LiDAR is on:
      1          : Decrease points by 1000               (SHIFT + 1 Increases by 1000)
      2          : Decrease channels by 1                (SHIFT + 2 Increases by 1)
      3          : Decrease horizontal FoV by 10 degrees (SHIFT + 3 Increases by 10)
      4          : Decrease rotations per second by 1    (SHIFT + 4 Increases by 1)
      5          : Decrease upper vertical FoV by 1      (SHIFT + 5 Increases by 1)
      6          : Decrease lower vertical FoV by 1      (SHIFT + 6 Increases by 1)
      0          : Decrease maximum range by 1 meter     (SHIFT + 0 Increases by 1)
      -          : Decrease minimum angle by 1 degree    (SHIFT + - Increases by 1)
      =          : Decrease maximum angle by 1 degree    (SHIFT + = Increases by 1)
    other radar/LiDAR:
      7          : If there is a car to be ignored by sensor, it will toggle the ignore on and off
      8          : Sends a beam forward if this beam hits a car, it will update which car will be ignored by the sensors
    CTRL + one of (`,1,2,3,4,6,8):
      `          : swap to mode 0
      other      : swap to mode based on number pressed
      note these are enabled/disabled depending on what cables are connected (1/2/6 are disabled with no LFA6U etc.)
    C            : change weather (Shift+C reverse)
    Backspace    : change vehicle

    R            : toggle recording images to disk

    CTRL + R     : toggle recording of simulation (replacing any previous)
    CTRL + P     : start replaying last recorded simulation
    CTRL + +     : increments the start time of the replay by 1 second (+SHIFT = 10 seconds)
    CTRL + -     : decrements the start time of the replay by 1 second (+SHIFT = 10 seconds)

    F1           : toggle HUD
    H/?          : toggle help
    ESC          : quit
"""

from __future__ import print_function


# ==============================================================================
# -- find carla module ---------------------------------------------------------
# ==============================================================================


import glob
import os
import sys

try:
    sys.path.append(glob.glob(os.path.join(sys.path[0],'carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64')))[0])
except IndexError:
    print("Failed to import egg")
    pass


# ==============================================================================
# -- imports -------------------------------------------------------------------
# ==============================================================================


import carla

from carla import ColorConverter as cc

import argparse
import collections
import datetime
import time
import logging
import math
import random
import re
import weakref
import socket
import json
import threading
import queue
import itertools
import datetime

try:
    import pygame
    from pygame.locals import KMOD_CTRL
    from pygame.locals import KMOD_SHIFT
    from pygame.locals import K_0
    from pygame.locals import K_9
    from pygame.locals import K_BACKQUOTE
    from pygame.locals import K_BACKSPACE
    from pygame.locals import K_COMMA
    from pygame.locals import K_DOWN
    from pygame.locals import K_ESCAPE
    from pygame.locals import K_F1
    from pygame.locals import K_LEFT
    from pygame.locals import K_PERIOD
    from pygame.locals import K_RIGHT
    from pygame.locals import K_SLASH
    from pygame.locals import K_SPACE
    from pygame.locals import K_TAB
    from pygame.locals import K_UP
    from pygame.locals import K_a
    from pygame.locals import K_c
    from pygame.locals import K_g
    from pygame.locals import K_d
    from pygame.locals import K_h
    from pygame.locals import K_m
    from pygame.locals import K_n
    from pygame.locals import K_o
    from pygame.locals import K_p
    from pygame.locals import K_q
    from pygame.locals import K_r
    from pygame.locals import K_s
    from pygame.locals import K_w
    from pygame.locals import K_l
    from pygame.locals import K_i
    from pygame.locals import K_z
    from pygame.locals import K_x
    from pygame.locals import K_k
    from pygame.locals import K_v
    from pygame.locals import K_MINUS
    from pygame.locals import K_EQUALS
    from pygame.locals import K_RETURN
    from pygame.locals import K_LEFTBRACKET
    from pygame.locals import K_1
    from pygame.locals import K_2
    from pygame.locals import K_3
    from pygame.locals import K_4
    from pygame.locals import K_5
    from pygame.locals import K_6
    from pygame.locals import K_7
    from pygame.locals import K_8
except ImportError:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed')

try:
    import numpy as np
except ImportError:
    raise RuntimeError('cannot import numpy, make sure numpy package is installed')

sys.path.append((os.path.join(os.path.dirname(os.path.abspath(__file__)), 'carla')))
from agents.navigation.behavior_agent import BehaviorAgent  # pylint: disable=import-error
from configparser import ConfigParser
# ==============================================================================
# -- Globals ----------------------------------------------------------
# ==============================================================================
#TODO bit of a hack to avoid another thread / socket but letting the GUI send "kill"
#     to handle_PASTA_sock thread to quit this
g_quit = False
g_ignition_on = False
# TODO bit of a hack but need to respawn agent when back space is pressed
g_respawn_agent = False
g_reroute_agent = False
g_reached_goal = False
# TODO also bit of hack lets do only 1 calculation of RPM per tick
g_rpm_this_tick = 0
# TODO going to have to refactor KeyboardControl as need a third global to fix
# TODO idea make parse_event object so return quit yes/no + a 2nd object with all of these
g_window_resize_event = False
g_window_resize_event_size = (0,0)
# have glo0bals for another thread pass; TODO should this be LifoQueue? basically am going to have writing faster than inputing 
# so would need to do something like if empty: keep writing current
# but don't think need a queue as doesn't matter if have partial write I don't think (i.e throttle from time t-1 brake from t)
#
g_send_mutex = threading.Lock() # need this for vehicle change or else will crash send thread very quickly
g_cur_control = carla.VehicleControl()
g_cur_radar_min = 10000 # arbitrary value > radar range
g_cur_bl_lidar_min = 10000 # arbitrary value > radar range
g_cur_br_lidar_min = 10000 # arbitrary value > radar range
g_pre_player  = None
g_ger_control = 0 # name is kinda bad bbut want it to match other for gear
g_external_gear_idx = 1
g_current_lights = None
BIG_PLAYER_HEIGHT = 1.0
BIG_PLAYER_LIDAR_HEIGHT = 7
# bigger number --> narrower angle
# if 0 means will change lower fov so that DFLT_HEIGHT and BIG_PLAYER_HEIGHT hit same spot on grnd
BIG_PLAYER_LIDAR_DEG_ADDITION = 5
DFLT_LIDAR_HEIGHT = 2.8
g_mode = 0
g_changing_mode = False
def find_weather_presets():
    rgx = re.compile('.+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)')
    name = lambda x: ' '.join(m.group(0) for m in rgx.finditer(x))
    presets = [x for x in dir(carla.WeatherParameters) if re.match('[A-Z].+', x)]
    return [(getattr(carla.WeatherParameters, x), name(x)) for x in presets]


def get_actor_display_name(actor, truncate=250):
    name = ' '.join(actor.type_id.replace('_', '.').title().split('.')[1:])
    return (name[:truncate - 1] + u'\u2026') if len(name) > truncate else name


# ==============================================================================
# -- World ---------------------------------------------------------------------
# ==============================================================================

class World(object):
    def __init__(self, carla_world, hud, args):
        self.world = carla_world
        self.actor_role_name = args.rolename
        try:
            self.map = self.world.get_map()
        except RuntimeError as error:
            print('RuntimeError: {}'.format(error))
            print('  The server could not send the OpenDRIVE (.xodr) file:')
            print('  Make sure it exists, has the same name of your town, and is correct.')
            sys.exit(1)
        self.hud = hud
        self.player = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.gnss_sensor = None
        self.imu_sensor = None
        self.enable_id_ignore = True
        self.id_ignore_sensor = args.attack_id_to_ignore
        self.radar_sensor = None
        self.lidar_sensor = None
        self.camera_manager = None
        self._weather_presets = find_weather_presets()
        self._weather_index = 0
        self._actor_filter = args.filter
        self._gamma = args.gamma
        self.big_player  = False
        self.restart()
        self.world.on_tick(hud.on_world_tick)
        self.recording_enabled = False
        self.recording_start = 0
        self.can_addr = (args.can_host, args.can_port)
        self.din_addr = (args.data_in_host, args.data_in_port)
        self.stealth_car = None
        self.lidar_min   = args.lidar_min
        self.lidar_max   = args.lidar_max
        self.lidar_range = args.lidar_range

    def set_hud(self, hud):
        self.hud = hud
        self.world.on_tick(hud.on_world_tick)
         # Set up the sensors.
        self.collision_sensor.set_hud(self.hud)
        self.lane_invasion_sensor.set_hud(self.hud)
        # Keep same camera config if the camera manager exists.
        cam_index = self.camera_manager.index if self.camera_manager is not None else 0
        cam_pos_index = self.camera_manager.transform_index if self.camera_manager is not None else 0

        self.camera_manager.sensor.destroy()
        self.camera_manager = CameraManager(self.player, self.hud, self._gamma)

        self.camera_manager.transform_index = cam_pos_index
        self.camera_manager.set_sensor(cam_index, notify=False)
        

    def restart(self):
        self.player_max_speed = 1.589
        self.player_max_speed_fast = 3.713
        # Keep same camera config if the camera manager exists.
        cam_index = self.camera_manager.index if self.camera_manager is not None else 0
        cam_pos_index = self.camera_manager.transform_index if self.camera_manager is not None else 0
        # Get a random blueprint.
        filts = self._actor_filter.split(",")
        filteredLibs = []
        for i in filts:
            actors = self.world.get_blueprint_library().filter(i)
            if actors:
                filteredLibs.append(actors)
        if filteredLibs == []:
            print("Error: no vehicles for filter:", self._actor_filter, ". Please specify a less restricitve filter via the --filter option.")
            quit()
        filteredLibs = list(itertools.chain.from_iterable(filteredLibs))
        finalLibs = []

        # remove any non vehicles and motorcycles
        for i in filteredLibs:
            try:
                numWheels = i.get_attribute("number_of_wheels")
                if numWheels.as_int() > 2:
                    finalLibs.append(i)
                #hasLights = i.get_attribute("has_lights") not in 0.9.11 but is in in 0.9.14
            except:
                pass
        filteredLibs = finalLibs

        blueprint = random.choice(filteredLibs)

        blueprint.set_attribute('role_name', self.actor_role_name)
        if blueprint.has_attribute('color'):
            color = random.choice(blueprint.get_attribute('color').recommended_values)
            blueprint.set_attribute('color', color)
        if blueprint.has_attribute('driver_id'):
            driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
            blueprint.set_attribute('driver_id', driver_id)
        if blueprint.has_attribute('is_invincible'):
            blueprint.set_attribute('is_invincible', 'true')
        # set the max speed
        if blueprint.has_attribute('speed'):
            self.player_max_speed = float(blueprint.get_attribute('speed').recommended_values[1])
            self.player_max_speed_fast = float(blueprint.get_attribute('speed').recommended_values[2])

        # Spawn the player.
        if self.player is not None:
            spawn_point = self.player.get_transform()
            spawn_point.location.z += 2.0
            spawn_point.rotation.roll = 0.0
            spawn_point.rotation.pitch = 0.0
            self.destroy()
            self.player = self.world.try_spawn_actor(blueprint, spawn_point)
        while self.player is None:
            if not self.map.get_spawn_points():
                print('There are no spawn points available in your map/town.')
                print('Please add some Vehicle Spawn Point to your UE4 scene.')
                sys.exit(1)
            spawn_points = self.map.get_spawn_points()
            spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()
            self.player = self.world.try_spawn_actor(blueprint, spawn_point)
        # Set up the sensors.
        self.collision_sensor = CollisionSensor(self.player, self.hud)
        self.lane_invasion_sensor = LaneInvasionSensor(self.player, self.hud)
        self.gnss_sensor = GnssSensor(self.player)
        self.imu_sensor = IMUSensor(self.player)
        self.camera_manager = CameraManager(self.player, self.hud, self._gamma)
        self.camera_manager.transform_index = cam_pos_index
        self.camera_manager.set_sensor(cam_index, notify=False)
        actor_type = get_actor_display_name(self.player)
        self.hud.notification(actor_type)
        global g_respawn_agent
        g_respawn_agent = True
        print('Actor id:', self.player.id)
        self.big_player = self.player.bounding_box.extent.z > BIG_PLAYER_HEIGHT

    def next_weather(self, reverse=False):
        self._weather_index += -1 if reverse else 1
        self._weather_index %= len(self._weather_presets)
        preset = self._weather_presets[self._weather_index]
        self.hud.notification('Weather: %s' % preset[1])
        self.player.get_world().set_weather(preset[0])

    def toggle_radar(self):
        if self.radar_sensor is None:
            if self.lidar_sensor is not None:
                self.lidar_sensor.sensor.destroy()
                self.lidar_sensor = None
            if self.enable_id_ignore:
                self.radar_sensor = RadarSensor(self.player, self.id_ignore_sensor)
            else:
                self.radar_sensor = RadarSensor(self.player)
        elif self.radar_sensor.sensor is not None:
            self.radar_sensor.sensor.destroy()
            self.radar_sensor = None

    def toggle_lidar(self):
        if self.lidar_sensor is None:
            if self.radar_sensor is not None:
                self.radar_sensor.sensor.destroy()
                self.radar_sensor = None
            if self.enable_id_ignore:
                self.lidar_sensor = LidarSensor(self.player, self.hud, self.lidar_min, self.lidar_max, self.lidar_range, self.big_player, self.id_ignore_sensor)
            else:
                self.lidar_sensor = LidarSensor(self.player, self.hud, self.lidar_min, self.lidar_max, self.lidar_range, self.big_player)
        elif self.lidar_sensor.sensor is not None:
            self.lidar_sensor.sensor.destroy()
            self.lidar_sensor = None

    def tick(self, clock):
        self.hud.tick(self, clock)

    def render(self, display):
        self.camera_manager.render(display)
        self.hud.render(display)

    def destroy_sensors(self):
        self.camera_manager.sensor.destroy()
        self.camera_manager.sensor = None
        self.camera_manager.index = None

    def destroy(self):
        if self.radar_sensor is not None:
            self.toggle_radar()
        if self.lidar_sensor is not None:
            self.toggle_lidar()
        actors = [
            self.camera_manager.sensor,
            self.collision_sensor.sensor,
            self.lane_invasion_sensor.sensor,
            self.gnss_sensor.sensor,
            self.imu_sensor.sensor,
            self.player]
        for actor in actors:
            if actor is not None:
                actor.destroy()


# ==============================================================================
# -- KeyboardControl -----------------------------------------------------------
# ==============================================================================

def carla_to_pasta_light_map(current_lights):
    # NOTE reverse order here carla as you cycle through these | them together PASTA they are distinct so just taking the highest one available
    pastaPassing = 0
    if   current_lights & carla.VehicleLightState.HighBeam:
        if not (current_lights & carla.VehicleLightState.LowBeam or current_lights & carla.VehicleLightState.Position):
            pastaPassing = 1
            pastaFrontLights = 6
        else:
            if current_lights & carla.VehicleLightState.LowBeam:
                pastaFrontLights = 7
            else:
                pastaFrontLights = 5
    elif current_lights & carla.VehicleLightState.LowBeam:
        pastaFrontLights = 3
    elif current_lights & carla.VehicleLightState.Position:
        pastaFrontLights = 1
    else:
        pastaFrontLights = 0      

    if  (current_lights & carla.VehicleLightState.LeftBlinker) and (current_lights & carla.VehicleLightState.RightBlinker):
        pastaTurnLights = 4
    elif current_lights & carla.VehicleLightState.LeftBlinker:
        pastaTurnLights = 1
    elif current_lights & carla.VehicleLightState.RightBlinker:
        pastaTurnLights = 2
    else: 
        pastaTurnLights = 0

    return pastaFrontLights, pastaTurnLights, pastaPassing

def carla_to_pasta_steer_map(steer):
    # clamp to be in range -1 to 1 otherwise conversion will fail
    if steer < -1.0:
        steer = -1.0
    if steer > 1.0:
        steer = 1.0
    pastaSteer = (int)(steer * 0x1FF)
    if (pastaSteer & (1 << (16 - 1))) != 0:
        pastaSteer += 1<<16
    return pastaSteer

def update_hud_sensor(world):
    if   world.lidar_sensor is not None:
        world.hud.sensor_type = 'LiDAR'
        world.hud.sensor_params = [
            'Ignore: %s for ID %s' % ("On" if world.enable_id_ignore else "Off", "-" if not world.id_ignore_sensor else str(world.id_ignore_sensor)),
            'Points  : %d' % world.lidar_sensor.points_per_second,
            'Channels: %d' % world.lidar_sensor.channels,
            'H FoV   : %d' % world.lidar_sensor.horizontal_fov,
            'V FoV   : (%d - %d)' % (world.lidar_sensor.lower_fov, world.lidar_sensor.upper_fov),
            'Rot/sec : %d' % world.lidar_sensor.rotation_frequency,
            'Angle   : (%.2f - %.2f)' % (world.lidar_sensor.MIN_ANGLE, world.lidar_sensor.MAX_ANGLE),
            'Range   : %.2f' % world.lidar_sensor.MAX_RANGE
        ]

    elif world.radar_sensor is not None:
        world.hud.sensor_type = 'Radar'
        world.hud.sensor_params = [
            'Ignore: %s for ID %s' % ("On" if world.enable_id_ignore else "Off", "-" if not world.id_ignore_sensor else str(world.id_ignore_sensor)),
            'Points  : %d' % world.radar_sensor.points_per_second,
            'H FoV   : %d' % world.radar_sensor.h_fov,
            'V FoV   : %d' % world.radar_sensor.v_fov,
            'Win Size: %d' % world.radar_sensor.WIN_SIZE
        ]
    else:
        world.hud.sensor_type = ''

class KeyboardControl(object):
    """Class that handles keyboard input."""
    def __init__(self, world, start_in_autopilot, controller_type, send_sock, sock_addr):
        self._autopilot_enabled = start_in_autopilot
        self.controller_type = controller_type
        if isinstance(world.player, carla.Vehicle):
            self._control = carla.VehicleControl()
            self._last_joystick = carla.VehicleControl() # need to save values when autopilot is enabled to make switches cleaner
            self._physics_control = world.player.get_physics_control()
            self._control.manual_gear_shift = True
            self._control.hand_brake = True
            self._lights = carla.VehicleLightState.NONE
            self._otherLights = carla.VehicleLightState.NONE
            self._turnLights  = carla.VehicleLightState.NONE
            self._frontLights = carla.VehicleLightState.NONE
            self._external_gear_idx = 0
            self._external_gears = ["P", "R", "N", "D", "L"]
            self._gear_change = 0
            self._last_gear = world.player.get_control().gear
            self._cycle_ascend = True
            self._prev_mode = g_mode
            # bit of a mess but need this to send
            self._send_sock = send_sock
            self._sock_addr = sock_addr
            # world.player.set_autopilot(self._autopilot_enabled) instead using agent 
            world.player.set_light_state(self._lights) 
            world.player.apply_control(self._control)
        elif isinstance(world.player, carla.Walker):
            self._control = carla.WalkerControl()
            self._autopilot_enabled = False
            self._rotation = world.player.get_transform().rotation
        else:
            raise NotImplementedError("Actor type not supported")
        self._steer_cache = 0.0
        world.hud.notification("Press 'H' or '?' for help.", seconds=4.0)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.can_addr = world.can_addr
        self.din_addr = world.din_addr
        self.use_joystick = False
        world.hud._autopilot_enabled = self._autopilot_enabled

        pygame.joystick.init()
        numJoy = pygame.joystick.get_count()
        if numJoy >= 1:
            print("Found a joystick")
            print(self.controller_type)
            self._joystick = pygame.joystick.Joystick(0)
            if numJoy > 1:
                print("Multiple joysticks detected; using first one found")
        else:
            self._joystick = None

        if self._joystick:
            self._joystick.init()
            self     .use_joystick = True
            world.hud.use_joystick = True
            # TODO explicitly removed config parser for now reasonbeing would need to make it much more complicated
            # to handle other controller types. Basically would need brake = 1; brake_func = (x + 1) / 2 or something
            # as xbox and the racing wheel are very different
            if   self.controller_type == "Xbox":
                self.steer_idx    = 0
                self.brake_idx    = 2
                self.throttle_idx = 5
                self.shift_up_idx  = 5
                self.shift_dwn_idx = 4
                self.light_idx     = 3
                self.left_turn_idx = 2
                self.rght_turn_idx = 1
                self.hand_brke_idx = 0
                self.passing_idx   = 9
                self.ignition_idx  = 9
            elif self.controller_type == "DrivingForce GT":
                self.steer_idx     = 0
                self.brake_idx     = 2
                self.throttle_idx  = 1
                self.shift_up_idx  = 13
                self.shift_dwn_idx = 12
                self.light_idx     = 3
                self.left_turn_idx = 1
                self.rght_turn_idx = 2
                self.hand_brke_idx = 0
                self.passing_idx   = 10
                self.ignition_idx  = 20
            else:
                print("Unrecognized controller type")

    def gear_up(self, world):
        self._control.gear = self._control.gear + 1
        self._gear_change = 1
        if self._external_gear_idx > 0:
            self._external_gear_idx = self._external_gear_idx - 1
            self._last_gear = world.player.get_control().gear
    
    def gear_down(self, world):
        self._control.gear = max(-1, self._control.gear - 1)
        self._gear_change = 2
        if self._external_gear_idx < len(self._external_gears) - 1:
            self._external_gear_idx = self._external_gear_idx + 1
            self._last_gear = world.player.get_control().gear

    def cycle_lights(self, world):
        if self._cycle_ascend:
            if not self._lights & carla.VehicleLightState.Position:
                world.hud.notification("Position lights")
                self._frontLights |= carla.VehicleLightState.Position
            else:
                world.hud.notification("Low beam lights")
                self._frontLights |= carla.VehicleLightState.LowBeam
            if self._lights & carla.VehicleLightState.LowBeam:
                world.hud.notification("High beam lights")
                self._frontLights |= carla.VehicleLightState.HighBeam
                self._cycle_ascend = False
        else:
            if self._lights & carla.VehicleLightState.HighBeam:
                world.hud.notification("Low beam lights")
                self._frontLights ^= carla.VehicleLightState.HighBeam
            elif self._lights & carla.VehicleLightState.LowBeam:
                world.hud.notification("Position lights")
                self._frontLights ^= carla.VehicleLightState.LowBeam
            else:
                world.hud.notification("Lights Off")
                self._frontLights ^= carla.VehicleLightState.Position
                self._cycle_ascend = True

    # things that need to be reset when we swap modes
    #TODO also in data_in for mode 4
    def update_mode(self, world, mode, user_initiated=True):
        global g_mode, g_changing_mode, g_pasta_gear, g_external_gear_idx
        # not actually changing mode just pressed the same button
        if mode == g_mode:
            return
        previous_mode = g_mode
        g_mode = mode
        g_changing_mode = user_initiated
        world.hud.update_mode(mode)
        world.hud.notification("mode "+ str(mode))
        # TODO no deep copy of these
        self._control.throttle     = world.player.get_control().throttle
        self._control.steer        = world.player.get_control().steer
        self._control.brake        = world.player.get_control().brake
        self._control.hand_brake   = world.player.get_control().hand_brake
        g_pasta_control.throttle   = world.player.get_control().throttle
        g_pasta_control.steer      = world.player.get_control().steer
        g_pasta_control.brake      = world.player.get_control().brake
        g_pasta_control.hand_brake = world.player.get_control().hand_brake
        
        if previous_mode != 2:
            self._external_gear_idx = g_pasta_gear - 1 # 1 index -> 0 index
        else:
            g_pasta_gear = self._external_gear_idx + 1
            g_external_gear_idx = self._external_gear_idx
        if self._external_gear_idx == 0 or self._external_gear_idx == 2: #P/N
            self._control.gear = 0
        elif self._external_gear_idx == 1:
            self._control.gear = -1
        elif self._external_gear_idx == 3:
            self._control.gear = 3
        elif self._external_gear_idx == 4:
            self._control.gear = 1

        # if swapping to mode 6 or 8 this means by default that auto pilot is on
        if mode == 6 or mode == 8:
            self.     _autopilot_enabled = True
            world.hud._autopilot_enabled = True
            global g_reroute_agent
            g_reroute_agent = True
        else: # in basically all other modes the autopilot needs to turn off
            self.     _autopilot_enabled = False
            world.hud._autopilot_enabled = False

        # if we are swapping to a mode where autopilot is off and it was on before:
        if (mode == 0 or mode == 2 or mode == 4) and (previous_mode == 6 or previous_mode == 8):
            # need to load joystick values changes we got while it was on
            self._control.throttle   = self._last_joystick.throttle
            self._control.steer      = self._last_joystick.steer
            self._control.brake      = self._last_joystick.brake
            self._control.gear       = self._last_joystick.gear

        self._steer_cache = 0.0

    def parse_events(self, client, world, clock, args, auto_agent):
        if isinstance(self._control, carla.VehicleControl):
            current_lights    = self._lights
        global g_ignition_on
        # if in mode 2 or 4 and using joystick disable keyboard gear change to protect PASTA CARLA gear sync (sync gear via gear change stick movement not setting gear directly so more brittle)
        # if not in mode 2 or 4 doesn't matter can interchange keyboard and joystick
        mode = g_mode
        joystick_mode_check = (
                (    (mode == 4 or mode == 2) and not self.use_joystick)
            or  (not (mode == 4 or mode == 2))
        )
        pastaControl = mode == 1 or mode == 3
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            elif event.type == pygame.VIDEORESIZE:
                global g_window_resize_event
                global g_window_resize_event_size
                g_window_resize_event = True
                g_window_resize_event_size = event.dict['size']
            #elif event.type == pygame.VIDEOEXPOSE:  # handles window minimising/maximising TODO can I just ignore? this seems to always trigger with above
            elif event.type == pygame.JOYAXISMOTION:
                if args.debug_controller:
                    print(event)
                if not self.use_joystick:
                    continue
                if   self.controller_type == "Xbox":
                    if event.dict['axis'] == self.steer_idx: # already between [-1, 1]
                        self._last_joystick.steer = event.dict['value']
                    elif event.dict['axis'] == self.brake_idx:
                        self._last_joystick.brake = (event.dict['value'] - (-1))/2 # [-1,1] -> [0,1]
                    elif event.dict['axis'] == self.throttle_idx:
                        self._last_joystick.throttle = (event.dict['value'] - (-1))/2 # [-1,1] -> [0,1]

                elif self.controller_type == "DrivingForce GT":
                    if event.dict['axis'] == self.steer_idx: # already between [-1, 1] TODO
                        self._last_joystick.steer = event.dict['value']
                    elif event.dict['axis'] == self.brake_idx: 
                        self._last_joystick.brake    = (event.dict['value'] * -0.5) + 0.5 # [1, -1] - > [0, 1]
                    elif event.dict['axis'] == self.throttle_idx:
                        self._last_joystick.throttle = (event.dict['value'] * -0.5) + 0.5 # [1, -1] - > [0, 1]
                if not self._autopilot_enabled:
                    self._control.steer    = self._last_joystick.steer
                    self._control.brake    = self._last_joystick.brake
                    self._control.throttle = self._last_joystick.throttle
            elif event.type == pygame.JOYBUTTONUP:
                if not self.use_joystick or pastaControl:
                    continue
                if   event.dict['button'] == self.shift_up_idx:
                    self._gear_change = 0
                elif event.dict['button'] == self.shift_dwn_idx:
                    self._gear_change = 0

            elif event.type == pygame.JOYBUTTONDOWN:
                if args.debug_controller:
                    print(event)
                if not self.use_joystick or pastaControl:
                    continue
                if   event.dict['button'] == self.shift_up_idx:
                    self.gear_up(world)
                elif event.dict['button'] == self.shift_dwn_idx:
                    self.gear_down(world)
                elif event.dict['button'] == self.hand_brke_idx:
                    self._control.hand_brake = self._control.hand_brake = not self._control.hand_brake
                elif event.dict['button'] == self.light_idx:
                    self.cycle_lights(world)
                elif event.dict['button'] == self.left_turn_idx:
                    self._turnLights ^= carla.VehicleLightState.LeftBlinker
                elif event.dict['button'] == self.rght_turn_idx:
                    self._turnLights ^= carla.VehicleLightState.RightBlinker
                elif event.dict['button'] == self.passing_idx:
                    self._frontLights ^= carla.VehicleLightState.HighBeam
                elif event.dict['button'] == self.ignition_idx and g_mode == 0:
                    g_ignition_on = not g_ignition_on
            elif event.type == pygame.JOYHATMOTION:
                if args.debug_controller:
                    print(event)
            elif event.type == pygame.JOYBALLMOTION:
                if args.debug_controller:
                    print(event)
            elif event.type == pygame.KEYDOWN:
                # want this to send 1 while holding up and have KEYUP event resent to sending 0
                # TODO probably can kill manual_gear shift / vehicle control checks here; should probably never have a walker or automatic gear for manual control anymore I think
                if isinstance(self._control, carla.VehicleControl):
                    # in mode 2 or 4 with joystick on stop gear change to prevent out of sync errors
                    if not pastaControl and not self.use_joystick:
                        if   self._control.manual_gear_shift and event.key == K_COMMA:
                            self.gear_down(world)
                        elif self._control.manual_gear_shift and event.key == K_PERIOD:
                            self.gear_up(world)
                        if event.key == K_SPACE: # bit weird having this here but need it on down to mimic how PASTA works
                            self._control.hand_brake = not self._control.hand_brake
            elif event.type == pygame.KEYUP:
                if self._is_quit_shortcut(event.key):
                    return True
                elif event.key == K_k:
                    self.use_joystick = not self.use_joystick
                    world.hud.notification(
                            'Controller %s' % ('On' if self.use_joystick else 'Off'))
                    world.hud.use_joystick = self.use_joystick
                elif event.key == K_BACKSPACE:
                    g_send_mutex.acquire()
                    #taking this out not using world.set_autopilot
                    #if self._autopilot_enabled:
                    #    world.player.set_autopilot(False)
                    #    world.restart()
                    #    world.player.set_autopilot(True)
                    #else:
                    world.restart()
                    # want to save this but if spawning a new vehicle need to reget the physics control
                    self._physics_control = world.player.get_physics_control()
                    g_send_mutex.release()
                elif event.key == K_v:
                    world.hud.toggle_data_source()
                elif event.key == K_F1:
                    world.hud.toggle_info()
                elif event.key == K_h or (event.key == K_SLASH and pygame.key.get_mods() & KMOD_SHIFT):
                    world.hud.help.toggle()
                elif event.key == K_TAB:
                    world.camera_manager.toggle_camera()
                elif event.key == K_c and pygame.key.get_mods() & KMOD_SHIFT:
                    world.next_weather(reverse=True)
                elif event.key == K_c:
                    world.next_weather()
                elif event.key == K_g and not pygame.key.get_mods() & KMOD_SHIFT:
                    world.toggle_radar()
                    update_hud_sensor(world)
                elif event.key == K_g and pygame.key.get_mods() & KMOD_SHIFT:
                    world.toggle_lidar()
                    update_hud_sensor(world)
                elif event.key == K_BACKQUOTE and not pygame.key.get_mods() & KMOD_CTRL:
                    world.camera_manager.next_sensor()
                elif event.key == K_n:
                    world.camera_manager.next_sensor()
                elif event.key == K_r and not (pygame.key.get_mods() & KMOD_CTRL):
                    world.camera_manager.toggle_recording()
                elif event.key == K_r and (pygame.key.get_mods() & KMOD_CTRL):
                    if (world.recording_enabled):
                        client.stop_recorder()
                        world.recording_enabled = False
                        world.hud.notification("Recorder is OFF")
                    else:
                        client.start_recorder("manual_recording.rec")
                        world.recording_enabled = True
                        world.hud.notification("Recorder is ON")
                elif event.key == K_p and (pygame.key.get_mods() & KMOD_CTRL):
                    # stop recorder
                    client.stop_recorder()
                    world.recording_enabled = False
                    # work around to fix camera at start of replaying
                    current_index = world.camera_manager.index
                    world.destroy_sensors()
                    # disable autopilot
                    self.     _autopilot_enabled = False
                    world.hud._autopilot_enabled = False
                    world.player.set_autopilot(self._autopilot_enabled)
                    world.hud.notification("Replaying file 'manual_recording.rec'")
                    # replayer
                    client.replay_file("manual_recording.rec", world.recording_start, 0, 0)
                    world.camera_manager.set_sensor(current_index)
                elif event.key == K_MINUS and (pygame.key.get_mods() & KMOD_CTRL):
                    if pygame.key.get_mods() & KMOD_SHIFT:
                        world.recording_start -= 10
                    else:
                        world.recording_start -= 1
                    world.hud.notification("Recording start time is %d" % (world.recording_start))
                elif event.key == K_EQUALS and (pygame.key.get_mods() & KMOD_CTRL):
                    if pygame.key.get_mods() & KMOD_SHIFT:
                        world.recording_start += 10
                    else:
                        world.recording_start += 1
                    world.hud.notification("Recording start time is %d" % (world.recording_start))
                # mode switch
                elif event.key == K_BACKQUOTE and (pygame.key.get_mods() & KMOD_CTRL) and 0 in args.available_modes:
                    self.update_mode(world, 0, False) # wording is off here while it is user initiated we are not expecting response back from PASTA
                elif event.key == K_1         and (pygame.key.get_mods() & KMOD_CTRL) and 1 in args.available_modes:
                    self.update_mode(world, 1)
                elif event.key == K_2         and (pygame.key.get_mods() & KMOD_CTRL) and 2 in args.available_modes:
                    self.update_mode(world, 2)
                elif event.key == K_3         and (pygame.key.get_mods() & KMOD_CTRL) and 3 in args.available_modes:
                    self.update_mode(world, 3)
                elif event.key == K_4         and (pygame.key.get_mods() & KMOD_CTRL) and 4 in args.available_modes:
                    self.update_mode(world, 4)
                elif event.key == K_6         and (pygame.key.get_mods() & KMOD_CTRL) and 1 in args.available_modes:
                    self.update_mode(world, 6)
                elif event.key == K_8         and (pygame.key.get_mods() & KMOD_CTRL) and 4 in args.available_modes:
                    self.update_mode(world, 8)
                if isinstance(self._control, carla.VehicleControl):
                    if not pastaControl:
                        if event.key == K_o:
                            global g_reroute_agent
                            world.hud.notification('Setting a new autopilot route')
                            g_reroute_agent = True
                        elif event.key == K_LEFTBRACKET:
                            args.debug_auto_waypoint = not args.debug_auto_waypoint
                            world.hud.notification(
                                'Show autopilot waypoints %s' % ('On' if args.debug_auto_waypoint else 'Off'))
                        elif event.key == K_p and not pygame.key.get_mods() & KMOD_CTRL:
                            # flip mode 2<->6
                            if   (mode == 2):
                                self.update_mode(world, 6)
                            elif (mode == 6):
                                self.update_mode(world, 2)
                            # flip mode 4<->8
                            elif (mode == 4):
                                self.update_mode(world, 8)
                            elif (mode == 8):
                                self.update_mode(world, 4)
                            # can't reach mode 1/3 here b/c of pastaControl check above
                            elif (mode == 0): # without pasta can just switch normally
                                self._autopilot_enabled = not self._autopilot_enabled
                                world.hud._autopilot_enabled = self._autopilot_enabled
                            world.hud.notification('Autopilot %s' % ('On' if self._autopilot_enabled else 'Off'))
                        if event.key == K_l and pygame.key.get_mods() & KMOD_CTRL:
                            self._otherLights ^= carla.VehicleLightState.Special1
                        elif event.key == K_l and pygame.key.get_mods() & KMOD_SHIFT:
                            self._frontLights ^= carla.VehicleLightState.HighBeam
                        elif event.key == K_l:
                            # Use 'L' key to switch between lights:
                            self.cycle_lights(world)
                        elif event.key == K_i:
                            self._otherLights ^= carla.VehicleLightState.Interior
                        elif event.key == K_z:
                            self._turnLights ^= carla.VehicleLightState.LeftBlinker
                        elif event.key == K_x:
                            self._turnLights ^= carla.VehicleLightState.RightBlinker
                        if not self.use_joystick:
                            if   self._control.manual_gear_shift and event.key == K_COMMA:
                                self._gear_change = 0
                            elif self._control.manual_gear_shift and event.key == K_PERIOD:
                                self._gear_change = 0
                    if event.key == K_8:
                        print("casting ray")
                        al = world.world.get_actors()
                        vehicles = al.filter("vehicle.*")
                        t = world.player.get_transform()
                        t.location.z = 1
                        start = t.location + 3 * t.get_forward_vector()
                        obj = world.world.project_point(start, t.get_forward_vector(), 50)
                        if obj is not None:
                            world.world.debug.draw_line(start, obj.location, life_time=5)
                            new_id_to_ignore = 0
                            for v in al:
                                if v.bounding_box.contains(obj.location, v.get_transform()):
                                    new_id_to_ignore = v.id
                                    break
                            if new_id_to_ignore != 0:
                                print("New id to ignore: ", new_id_to_ignore)
                                world.id_ignore_sensor = new_id_to_ignore
                        else:
                            print("no pt")
                    if world.lidar_sensor is not None:
                        if event.key == K_1 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.points_per_second = max(world.lidar_sensor.points_per_second - 1000, 0)
                            print("Lidar points", world.lidar_sensor.points_per_second)
                            world.lidar_sensor.update()
                        elif event.key == K_1 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.points_per_second += 1000
                            print("Lidar points", world.lidar_sensor.points_per_second)
                            world.lidar_sensor.update()

                        elif event.key == K_2 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.channels = max(world.lidar_sensor.channels - 1, 0)
                            print("Lidar channels", world.lidar_sensor.channels)
                            world.lidar_sensor.update()
                        elif event.key == K_2 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.channels += 1
                            print("Lidar channels", world.lidar_sensor.channels)
                            world.lidar_sensor.update()

                        elif event.key == K_3 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.horizontal_fov = max(world.lidar_sensor.horizontal_fov - 10, 10)
                            print("Lidar h fov", world.lidar_sensor.horizontal_fov)
                            world.lidar_sensor.update()
                        elif event.key == K_3 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.horizontal_fov = min(world.lidar_sensor.horizontal_fov + 10, 360)
                            print("Lidar h fov", world.lidar_sensor.horizontal_fov)
                            world.lidar_sensor.update()

                        elif event.key == K_4 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.rotation_frequency = max(world.lidar_sensor.rotation_frequency - 1, 0)
                            print("Lidar rotation frequency", world.lidar_sensor.rotation_frequency)
                            world.lidar_sensor.update()
                        elif event.key == K_4 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.rotation_frequency += 1
                            print("Lidar rotation frequency", world.lidar_sensor.rotation_frequency)
                            world.lidar_sensor.update()

                        elif event.key == K_5 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.upper_fov -= 1
                            print("Lidar upper_fov", world.lidar_sensor.upper_fov)
                            world.lidar_sensor.update()
                        elif event.key == K_5 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.upper_fov += 1
                            print("Lidar upper_fov", world.lidar_sensor.upper_fov)
                            world.lidar_sensor.update()

                        elif event.key == K_6 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.lower_fov -= 1
                            print("Lidar lower_fov", world.lidar_sensor.lower_fov)
                            world.lidar_sensor.update()
                        elif event.key == K_6 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.lower_fov += 1
                            print("Lidar lower_fov", world.lidar_sensor.lower_fov)
                            world.lidar_sensor.update()

                        elif event.key == K_7:
                            world.enable_id_ignore = not world.enable_id_ignore
                            if world.enable_id_ignore:
                                world.lidar_sensor.id_to_ignore = world.id_ignore_sensor
                            else:
                                world.lidar_sensor.id_to_ignore = 0
                            world.lidar_sensor.update()

                        elif event.key == K_0 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.MAX_RANGE -= 1
                            print("Lidar max range", world.lidar_sensor.MAX_RANGE)
                            # no need to update not actually a CARLA thing + nothing to change in sensor
                        elif event.key == K_0 and    pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.MAX_RANGE += 1
                            print("Lidar max range", world.lidar_sensor.MAX_RANGE)
                            # no need to update not actually a CARLA thing + nothing to change in sensor

                        elif event.key == K_MINUS and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.MIN_ANGLE -=1
                            print("Lidar min angle", world.lidar_sensor.MIN_ANGLE)
                            world.lidar_sensor.update()
                        elif event.key == K_MINUS and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.MIN_ANGLE +=1
                            print("Lidar min angle", world.lidar_sensor.MIN_ANGLE)
                            world.lidar_sensor.update()

                        elif event.key == K_EQUALS and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.MAX_ANGLE -=1
                            print("Lidar max angle", world.lidar_sensor.MAX_ANGLE)
                            world.lidar_sensor.update()
                        elif event.key == K_EQUALS and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.lidar_sensor.MAX_ANGLE +=1
                            print("Lidar max angle", world.lidar_sensor.MAX_ANGLE)
                            world.lidar_sensor.update()

                        update_hud_sensor(world)
                    if world.radar_sensor is not None:
                        if event.key == K_1 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.radar_sensor.points_per_second = max(world.radar_sensor.points_per_second - 100, 0)
                            print("Radar points", world.radar_sensor.points_per_second)
                            world.radar_sensor.update()
                        elif event.key == K_1 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.radar_sensor.points_per_second += 100
                            print("Radar points", world.radar_sensor.points_per_second)
                            world.radar_sensor.update()

                        if event.key == K_2 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.radar_sensor.h_fov -= 1
                            print("Radar horizontal_fov", world.radar_sensor.h_fov)
                            world.radar_sensor.update()
                        elif event.key == K_2 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.radar_sensor.h_fov += 1
                            print("Radar horizontal_fov", world.radar_sensor.h_fov)
                            world.radar_sensor.update()

                        elif event.key == K_3 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.radar_sensor.v_fov -= 1
                            print("Radar vertical_fov", world.radar_sensor.v_fov)
                            world.radar_sensor.update()
                        elif event.key == K_3 and     pygame.key.get_mods() & KMOD_SHIFT:
                            world.radar_sensor.v_fov += 1
                            print("Radar vertical_fov", world.radar_sensor.v_fov)
                            world.radar_sensor.update()

                        elif event.key == K_4 and not pygame.key.get_mods() & KMOD_SHIFT:
                            world.radar_sensor.WIN_SIZE = max(world.radar_sensor.WIN_SIZE - 100, 1)
                            print("Radar sliding window size", world.radar_sensor.WIN_SIZE)
                            world.radar_sensor.update()
                        elif event.key == K_4 and     pygame.key.get_mods() & KMOD_SHIFT:
                            if world.radar_sensor.WIN_SIZE == 1:
                                world.radar_sensor.WIN_SIZE = 100
                            else:
                                world.radar_sensor.WIN_SIZE += 100
                            print("Radar sliding window size", world.radar_sensor.WIN_SIZE)
                            world.radar_sensor.update()

                        elif event.key == K_5:
                            world.radar_sensor.print_min_distance = not world.radar_sensor.print_min_distance
                            world.radar_sensor.update()

                        elif event.key == K_7:
                            world.enable_id_ignore = not world.enable_id_ignore
                            if world.enable_id_ignore:
                                print("Sensor ignoring:" ,  world.id_ignore_sensor)
                                world.radar_sensor.id_to_ignore = world.id_ignore_sensor
                            else:
                                print("Turning off ignore")
                                world.radar_sensor.id_to_ignore = 0
                            world.radar_sensor.update()
                        update_hud_sensor(world)
                    if event.key == K_RETURN:
                        if g_mode == 0:
                            g_ignition_on = not g_ignition_on

            #else:
            #    print("Unknown event", event)
        #if not self._autopilot_enabled:
        if isinstance(self._control, carla.VehicleControl):
            if (not self._autopilot_enabled) and not self.use_joystick and not g_changing_mode:
                self._parse_vehicle_keys(pygame.key.get_pressed(), clock.get_time())
            elif self._autopilot_enabled:
                #TODO refactor
                global g_respawn_agent, g_reached_goal 
                if g_respawn_agent: # don't try and run_step on a destroyed object
                    return
                if (self._external_gear_idx == 3 or self._external_gear_idx == 4) and not g_reached_goal: # only let auto pilot do stuff if we are in D or L and haven't reached goal
                    agent_control = auto_agent.run_step(debug=args.debug_auto_waypoint)
                    self._control.throttle          = agent_control.throttle
                    self._control.steer             = agent_control.steer
                    self._control.brake             = agent_control.brake
                    self._control.manual_gear_shift = True # don't want auto pilot to be able to move in park so just handle gear changes ourselves
                    self._control.gear              = agent_control.gear
                else: # not in D or L just 0 it
                    self._control.throttle          = 0
                    self._control.steer             = 0
                    self._control.brake             = 1
                    self._control.manual_gear_shift = True 

                # print(agent_control)
                # TODO no lights?
                # TODO hand brake
                
            self._control.reverse = self._external_gear_idx == 1

            current_lights =  self._frontLights | self._turnLights | self._otherLights

            # Set automatic control-related vehicle lights
            if self._control.brake:
                current_lights |= carla.VehicleLightState.Brake
            else: # Remove the Brake flag
                current_lights &= carla.VehicleLightState.All ^ carla.VehicleLightState.Brake
            if self._control.reverse:
                current_lights |= carla.VehicleLightState.Reverse
            else: # Remove the Reverse flag
                current_lights &= carla.VehicleLightState.All ^ carla.VehicleLightState.Reverse
    
            # regardless of mode send data in the current ID
            self.sock.sendto(bytes("{:03x}".format(world.player.id), "ascii"), self.din_addr)

            self._lights = current_lights

            prec = world.player.get_control()

            # TODO all of this is to get state to the sending thread and it is messy should really refactor and think of a better way to do this
            # for now think this is ok 
            global g_cur_control, g_pre_player, g_ger_control, g_external_gear_idx, g_current_lights, g_cur_radar_min, g_cur_bl_lidar_min, g_cur_br_lidar_min
            g_cur_control = self._control
            if world.radar_sensor is not None:
                g_cur_radar_min = world.radar_sensor.min_distance
                # convert radar arg meter -> centimeter to match radar min + avoid detection on init
                if g_cur_radar_min < args.radar_range * 100 and g_cur_radar_min > 0.0:
                    world.hud.notification("Object within " + str(args.radar_range) + " meters detected on radar")
            else:
                g_cur_radar_min = -1
            if world.lidar_sensor is not None:
                g_cur_bl_lidar_min = world.lidar_sensor.bl_min_dist
                g_cur_br_lidar_min = world.lidar_sensor.br_min_dist
            else:
                g_cur_bl_lidar_min = -1
                g_cur_br_lidar_min = -1
            g_pre_player  = world.player
            g_ger_control = self._gear_change
            if not pastaControl: # when PASTA controls vehicle this is updated by HUD receive thread
                g_external_gear_idx = self._external_gear_idx
            g_current_lights = current_lights

            engine_rpm = self._physics_control.max_rpm * prec.throttle
            if prec.gear >= 0:
                try: 
                    engine_rpm *= self._physics_control.forward_gears[prec.gear].ratio
                except:
                    pass
            if engine_rpm > 10000:
                engine_rpm = 10000
            if engine_rpm < 600: 
                engine_rpm = 600
            engine_rpm = engine_rpm if g_ignition_on else 0
            global g_rpm_this_tick
            g_rpm_this_tick = engine_rpm
    
            if args.apply_control or (not g_changing_mode and (g_mode == 0 or g_mode == 2 or g_mode == 6)):
                if not g_ignition_on:
                    self._control.throttle = 0
                # TODO is there a reason to ever not do this if applying control? gut says no always want to try and map CARLA gears to PASTA (-1,0,1.. -> P,R,N etc.)
                if self._external_gear_idx == 0 or self._external_gear_idx == 2: #P/N
                    self._control.gear = 0
                elif self._external_gear_idx == 1:
                    self._control.gear = -1
                elif self._external_gear_idx == 3:
                    self._control.gear = 3
                elif self._external_gear_idx == 4:
                    self._control.gear = 1
                world.hud.set_gear(self._external_gears[self._external_gear_idx]) # TODO only mode 2? needs to be here for that 

                if prec.gear == 1 and (self._external_gear_idx != 4):
                    if self._control.throttle != 1.0:
                        self._control.throttle += 0.000001 #* clock.get_time()
                    else:
                        self._control.throttle -= 0.000001 #* clock.get_time()

                #print("self  ", self._control)
                #print("world ", prec)
                global g_pasta_gear
                g_pasta_gear = self._external_gear_idx + 1
                world.player.apply_control(self._control)
                world.player.set_light_state(carla.VehicleLightState(self._lights)) 

        elif isinstance(self._control, carla.WalkerControl):
            self._parse_walker_keys(pygame.key.get_pressed(), clock.get_time(), world)
            world.player.apply_control(self._control)    
            
    def _parse_vehicle_keys(self, keys, milliseconds):
        if keys[K_UP] or keys[K_w]:
            self._control.throttle = min(self._control.throttle + 0.01, 1)
        else:
            self._control.throttle = 0.0

        if keys[K_DOWN] or keys[K_s]:
            # TODO do we want this the same as throttle?
            self._control.brake = min(self._control.brake + 0.2, 1)
        else:
            self._control.brake = 0

        steer_increment = 5e-4 * milliseconds
        if keys[K_LEFT] or keys[K_a]:
            if self._steer_cache > 0:
                self._steer_cache = 0
            else:
                self._steer_cache -= steer_increment
        elif keys[K_RIGHT] or keys[K_d]:
            if self._steer_cache < 0:
                self._steer_cache = 0
            else:
                self._steer_cache += steer_increment
        else:
            self._steer_cache = 0.0
        # TODO whhy lock this to 0.7? for now switching to 1
        self._steer_cache = min(1.0, max(-1.0, self._steer_cache))
        self._control.steer = round(self._steer_cache, 1)

    def _parse_walker_keys(self, keys, milliseconds, world):
        self._control.speed = 0.0
        if keys[K_DOWN] or keys[K_s]:
            self._control.speed = 0.0
        if keys[K_LEFT] or keys[K_a]:
            self._control.speed = .01
            self._rotation.yaw -= 0.08 * milliseconds
        if keys[K_RIGHT] or keys[K_d]:
            self._control.speed = .01
            self._rotation.yaw += 0.08 * milliseconds
        if keys[K_UP] or keys[K_w]:
            self._control.speed = world.player_max_speed_fast if pygame.key.get_mods() & KMOD_SHIFT else world.player_max_speed
        self._control.jump = keys[K_SPACE]
        self._rotation.yaw = round(self._rotation.yaw, 1)
        self._control.direction = self._rotation.get_forward_vector()

    @staticmethod
    def _is_quit_shortcut(key):
        return (key == K_ESCAPE) or (key == K_q and pygame.key.get_mods() & KMOD_CTRL)


# ==============================================================================
# -- HUD -----------------------------------------------------------------------
# ==============================================================================


class HUD(object):
    def __init__(self, width, height, disable_light_state_display):
        self.dim = (width, height)
        font = pygame.font.Font(pygame.font.get_default_font(), 20)
        font_name = 'courier' if os.name == 'nt' else 'mono'
        fonts = [x for x in pygame.font.get_fonts() if font_name in x]
        default_font = 'ubuntumono'
        mono = default_font if default_font in fonts else fonts[0]
        mono = pygame.font.match_font(mono)
        self._font_mono = pygame.font.Font(mono, 12 if os.name == 'nt' else 14)
        self._notifications = FadingText(font, (width, 40), (0, height - 40))
        self.help = HelpText(pygame.font.Font(mono, 16), width, height)
        self.server_fps = 0
        self.frame = 0
        self.simulation_time = 0
        self._show_info = True
        self._info_text = []
        self._server_clock = pygame.time.Clock()
        self.use_external_gear = True #TODO HUD make it just mode or rename to more general
        self.use_pasta_values = g_mode != 2 and g_mode != 0 and g_mode != 6 # never use PASTA values for mode 2 don't get them
        self.pasta_control = carla.VehicleControl()
        self.pasta_rpm = 0
        self.pasta_kmh = 0
        self.pasta_gears = ["P", "R", "N", "D", "L"] # TODO reusing the thing in Keyboard control naming external == pasta
        self.external_gear = 'P'
        self.ls_display = not disable_light_state_display
        self.auto_pilot_goal = carla.Location()
        self.auto_pilot_next = carla.Location()
        self.auto_pilot_pts_until_goal = 21
        self.sensor_type = ''
        self.sensor_params = []
        self.prev_lights = carla.VehicleLightState.NONE
        self._autopilot_enabled = False
        self.use_joystick = False

    def set_autopilot_targets(self, auto_pilot_goal, auto_pilot_next, pts):
        self.auto_pilot_goal = auto_pilot_goal
        self.auto_pilot_next = auto_pilot_next
        self.auto_pilot_pts_until_goal = pts

    def on_world_tick(self, timestamp):
        self._server_clock.tick()
        self.server_fps = self._server_clock.get_fps()
        self.frame = timestamp.frame
        self.simulation_time = timestamp.elapsed_seconds

    def toggle_data_source(self):
        self.use_pasta_values = not self.use_pasta_values
        if self.use_pasta_values:
            self.notification("HUD using PASTA values")
        else:
            self.notification("HUD using CARLA values")

    def update_mode(self, mode):
        self.use_pasta_values = mode != 2 and mode != 0 and mode != 6

    def set_gear(self, gear):
        self.external_gear = gear

    def tick(self, world, clock):
        self._notifications.tick(world, clock)
        if not self._show_info:
            return
        # these do not ping the simulator
        t = world.player.get_transform()
        v = world.player.get_velocity()
        if not self.use_pasta_values:
            c = world.player.get_control()
            kmh = (3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2))
            rpm = g_rpm_this_tick
        else:
            c = self.pasta_control
            # probably always want carlaGear supplied by server
            c.gear = world.player.get_control().gear
            if g_mode == 1:
                kmh = (3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2))
                rpm = g_rpm_this_tick
            else:
                kmh = self.pasta_kmh
                rpm = self.pasta_rpm
        # this does
        if self.ls_display:
            try:
                l = world.player.get_light_state()
            except:
                l = carla.VehicleLightState.NONE
        compass = world.imu_sensor.compass
        heading = 'N' if compass > 270.5 or compass < 89.5 else ''
        heading += 'S' if 90.5 < compass < 269.5 else ''
        heading += 'E' if 0.5 < compass < 179.5 else ''
        heading += 'W' if 180.5 < compass < 359.5 else ''
        colhist = world.collision_sensor.get_collision_history()
        collision = [colhist[x + self.frame - 200] for x in range(0, 200)]
        max_col = max(1.0, max(collision))
        collision = [x / max_col for x in collision]
        vehicles = world.world.get_actors().filter('vehicle.*')
        self._info_text = [
            'Mode:    % 15d' % g_mode,
            'Autopilot: % 18s' % ('On' if self._autopilot_enabled else 'Off'),
            'Controller: % 17s' % ('On' if self.use_joystick else 'Off'),
            'Server:  % 16.0f FPS' % self.server_fps,
            'Client:  % 16.0f FPS' % clock.get_fps(),
            'Actor ID: %19s' % str(world.player.id),
            'Vehicle: % 20s' % get_actor_display_name(world.player, truncate=20),
            'Map: % 24s' % world.map.name,
            'Simulation time: % 12s' % datetime.timedelta(seconds=int(self.simulation_time)),
            '',
            'Speed:   % 15.0f km/h' % kmh,
            'RPM:   % 17d' % rpm,
            u'Compass:% 17.0f\N{DEGREE SIGN} % 2s' % (compass, heading),
            'Accelero: (%5.1f,%5.1f,%5.1f)' % (world.imu_sensor.accelerometer),
            'Gyroscop: (%5.1f,%5.1f,%5.1f)' % (world.imu_sensor.gyroscope),
            'Location  :(%5.1f,%5.1f)' % (t.location.x, t.location.y),
            'Next Point:(%5.1f,%5.1f)' % (self.auto_pilot_next.x, self.auto_pilot_next.y),
            'Goal Point:(%5.1f,%5.1f)' % (self.auto_pilot_goal.x, self.auto_pilot_goal.y),
            'Estimated Left: %d' % (self.auto_pilot_pts_until_goal),
            'GNSS:% 24s' % ('(% 2.6f, % 3.6f)' % (world.gnss_sensor.lat, world.gnss_sensor.lon)),
            'Height:  % 18.0f m' % t.location.z,
            '']
        if isinstance(c, carla.VehicleControl): 
            self._info_text += [
                ('Ignition:', (bool)(g_ignition_on)),
                ('Throttle:', c.throttle, 0.0, 1.0),
                ('Steer:', c.steer, -1.0, 1.0),
                ('Brake:', c.brake, 0.0, 1.0),
                ('Reverse:', c.reverse),
                ('Hand brake:', c.hand_brake),
                ('Manual:', c.manual_gear_shift)]
            if not self.use_external_gear:
                self._info_text += ['Gear:        %s' % {-1: 'R', 0: 'N'}.get(c.gear, c.gear)]
            else:
                self._info_text += ['Gear:        %s' % self.external_gear] 
                self._info_text += ['CarlaGear:   %s' % {-1: 'R', 0: 'N'}.get(c.gear, c.gear)]
        elif isinstance(c, carla.WalkerControl):
            self._info_text += [
                ('Speed:', c.speed, 0.0, 5.556),
                ('Jump:', c.jump)]
        if self.ls_display:
            lightDescrip = ''
            if   (l & carla.VehicleLightState.LeftBlinker) and (l & carla.VehicleLightState.RightBlinker):
                lightDescrip += 'Hazard'
            elif (l & carla.VehicleLightState.LeftBlinker):
                lightDescrip += 'Left Turn'
            elif (l & carla.VehicleLightState.RightBlinker):
                lightDescrip += 'Right Turn'
            if   (l & carla.VehicleLightState.Fog):
                lightDescrip += ' Fog'
            if (l & carla.VehicleLightState.HighBeam):
                lightDescrip += ' High Beam'
            if (l & carla.VehicleLightState.LowBeam):
                lightDescrip += ' Low Beam'
            if (l & carla.VehicleLightState.Position):
                lightDescrip += ' Position'
            if   (l & carla.VehicleLightState.Brake):
                lightDescrip += ' Brake'
            if   (l & carla.VehicleLightState.Reverse):
                lightDescrip += ' Reverse'
            if lightDescrip == '':
                lightDescrip = 'Off'
            self._info_text += [
                'Light state: %d' % l,
                lightDescrip,
            ]

        if self.sensor_type != '':
            self._info_text += [
                '',
                'Sensor: %s' % self.sensor_type
            ]
            self._info_text += self.sensor_params
            if g_cur_radar_min != -1:
                self._info_text += ['Min Dist: %dcm' % g_cur_radar_min]
            if g_cur_bl_lidar_min != -1:
                self._info_text += ['Min BL Dist: %dcm' % g_cur_bl_lidar_min]
            if g_cur_br_lidar_min != -1:
                self._info_text += ['Min BR Dist: %dcm' % g_cur_br_lidar_min]
            self._info_text += ['']

        self._info_text += [
            'Collision:',
            collision,
            '']

        self._info_text += ['Number of vehicles: % 8d' % len(vehicles)]
        if len(vehicles) > 1:
            self._info_text += ['Nearby vehicles:']
            distance = lambda l: math.sqrt((l.x - t.location.x)**2 + (l.y - t.location.y)**2 + (l.z - t.location.z)**2)
            vehicles = [(distance(x.get_location()), x) for x in vehicles if x.id != world.player.id]
            for d, vehicle in sorted(vehicles):
                if d > 200.0:
                    break
                vehicle_type = get_actor_display_name(vehicle, truncate=22)
                self._info_text.append('% 4dm %s' % (d, vehicle_type))

    def set_pasta_control(self, control, rpm, kmh, gear, frontLights):
        self.pasta_control = control
        self.pasta_rpm = rpm
        self.pasta_kmh = kmh
        if gear == 0:
            gear = 1
        if gear > len(self.pasta_gears):
            gear = len(self.pasta_gears)
        if g_mode != 2 and g_mode !=0: # if we are applying gear ourselves don't want PASTA changing it
            self.external_gear = self.pasta_gears[gear - 1]
        if frontLights != self.prev_lights:
            if   frontLights & carla.VehicleLightState.HighBeam:
                self.notification("High beam lights")
            elif frontLights & carla.VehicleLightState.LowBeam:
                self.notification("Low beam lights")
            elif frontLights & carla.VehicleLightState.Position:
                self.notification("Position lights")
            else:
                self.notification("Lights Off")
            self.prev_lights = frontLights

    def toggle_info(self):
        self._show_info = not self._show_info

    def notification(self, text, seconds=2.0):
        self._notifications.set_text(text, seconds=seconds)

    def error(self, text):
        self._notifications.set_text('Error: %s' % text, (255, 0, 0))

    def render(self, display):
        if self._show_info:
            info_surface = pygame.Surface((245, self.dim[1]))
            info_surface.set_alpha(200)
            display.blit(info_surface, (0, 0))
            v_offset = 4
            bar_h_offset = 100
            bar_width = 106
            for item in self._info_text:
                if v_offset + 18 > self.dim[1]:
                    break
                if isinstance(item, list):
                    if len(item) > 1:
                        points = [(x + 8, v_offset + 8 + (1.0 - y) * 30) for x, y in enumerate(item)]
                        pygame.draw.lines(display, (255, 136, 0), False, points, 2)
                    item = None
                    v_offset += 18
                elif isinstance(item, tuple):
                    if isinstance(item[1], bool):
                        rect = pygame.Rect((bar_h_offset, v_offset + 8), (6, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect, 0 if item[1] else 1)
                    else:
                        rect_border = pygame.Rect((bar_h_offset, v_offset + 8), (bar_width, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect_border, 1)
                        f = (item[1] - item[2]) / (item[3] - item[2])
                        if item[2] < 0.0:
                            rect = pygame.Rect((bar_h_offset + f * (bar_width - 6), v_offset + 8), (6, 6))
                        else:
                            rect = pygame.Rect((bar_h_offset, v_offset + 8), (f * bar_width, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect)
                    item = item[0]
                if item:  # At this point has to be a str.
                    surface = self._font_mono.render(item, True, (255, 255, 255))
                    display.blit(surface, (8, v_offset))
                v_offset += 18
        self._notifications.render(display)
        self.help.render(display)


# ==============================================================================
# -- FadingText ----------------------------------------------------------------
# ==============================================================================


class FadingText(object):
    def __init__(self, font, dim, pos):
        self.font = font
        self.dim = dim
        self.pos = pos
        self.seconds_left = 0
        self.surface = pygame.Surface(self.dim)

    def set_text(self, text, color=(255, 255, 255), seconds=2.0):
        text_texture = self.font.render(text, True, color)
        self.surface = pygame.Surface(self.dim)
        self.seconds_left = seconds
        self.surface.fill((0, 0, 0, 0))
        self.surface.blit(text_texture, (10, 11))

    def tick(self, _, clock):
        delta_seconds = 1e-3 * clock.get_time()
        self.seconds_left = max(0.0, self.seconds_left - delta_seconds)
        self.surface.set_alpha(500.0 * self.seconds_left)

    def render(self, display):
        display.blit(self.surface, self.pos)


# ==============================================================================
# -- HelpText ------------------------------------------------------------------
# ==============================================================================


class HelpText(object):
    """Helper class to handle text output using pygame"""
    def __init__(self, font, width, height):
        lines = __doc__.split('\n')
        self.font = font
        self.line_space = 18
        self.dim = (900, len(lines) * self.line_space + 12)
        self.pos = (0.6 * width - 0.5 * self.dim[0], 0.5 * height - 0.5 * self.dim[1])
        self.seconds_left = 0
        self.surface = pygame.Surface(self.dim)
        self.surface.fill((0, 0, 0, 0))
        for n, line in enumerate(lines):
            text_texture = self.font.render(line, True, (255, 255, 255))
            self.surface.blit(text_texture, (22, n * self.line_space))
            self._render = False
        self.surface.set_alpha(220)

    def toggle(self):
        self._render = not self._render

    def render(self, display):
        if self._render:
            display.blit(self.surface, self.pos)


# ==============================================================================
# -- CollisionSensor -----------------------------------------------------------
# ==============================================================================


class CollisionSensor(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self.history = []
        self._parent = parent_actor
        self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.collision')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: CollisionSensor._on_collision(weak_self, event))

    def set_hud(self, hud):
        self.hud = hud

    def get_collision_history(self):
        history = collections.defaultdict(int)
        for frame, intensity in self.history:
            history[frame] += intensity
        return history

    @staticmethod
    def _on_collision(weak_self, event):
        self = weak_self()
        if not self:
            return
        actor_type = get_actor_display_name(event.other_actor)
        self.hud.notification('Collision with %r' % actor_type)
        impulse = event.normal_impulse
        intensity = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
        self.history.append((event.frame, intensity))
        if len(self.history) > 4000:
            self.history.pop(0)


# ==============================================================================
# -- LaneInvasionSensor --------------------------------------------------------
# ==============================================================================


class LaneInvasionSensor(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self._parent = parent_actor
        self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.lane_invasion')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: LaneInvasionSensor._on_invasion(weak_self, event))

    def set_hud(self, hud):
        self.hud = hud

    @staticmethod
    def _on_invasion(weak_self, event):
        self = weak_self()
        if not self:
            return
        lane_types = set(x.type for x in event.crossed_lane_markings)
        text = ['%r' % str(x).split()[-1] for x in lane_types]
        self.hud.notification('Crossed line %s' % ' and '.join(text))


# ==============================================================================
# -- GnssSensor ----------------------------------------------------------------
# ==============================================================================


class GnssSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        self.lat = 0.0
        self.lon = 0.0
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.gnss')
        self.sensor = world.spawn_actor(bp, carla.Transform(carla.Location(x=1.0, z=2.8)), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: GnssSensor._on_gnss_event(weak_self, event))

    @staticmethod
    def _on_gnss_event(weak_self, event):
        self = weak_self()
        if not self:
            return
        self.lat = event.latitude
        self.lon = event.longitude


# ==============================================================================
# -- IMUSensor -----------------------------------------------------------------
# ==============================================================================


class IMUSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        self.accelerometer = (0.0, 0.0, 0.0)
        self.gyroscope = (0.0, 0.0, 0.0)
        self.compass = 0.0
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.imu')
        self.sensor = world.spawn_actor(
            bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(
            lambda sensor_data: IMUSensor._IMU_callback(weak_self, sensor_data))

    @staticmethod
    def _IMU_callback(weak_self, sensor_data):
        self = weak_self()
        if not self:
            return
        limits = (-99.9, 99.9)
        self.accelerometer = (
            max(limits[0], min(limits[1], sensor_data.accelerometer.x)),
            max(limits[0], min(limits[1], sensor_data.accelerometer.y)),
            max(limits[0], min(limits[1], sensor_data.accelerometer.z)))
        self.gyroscope = (
            max(limits[0], min(limits[1], math.degrees(sensor_data.gyroscope.x))),
            max(limits[0], min(limits[1], math.degrees(sensor_data.gyroscope.y))),
            max(limits[0], min(limits[1], math.degrees(sensor_data.gyroscope.z))))
        self.compass = math.degrees(sensor_data.compass)


# ==============================================================================
# -- RadarSensor ---------------------------------------------------------------
# ==============================================================================


class RadarSensor(object):
    def __init__(self, parent_actor, id_to_ignore=0):
        self.sensor = None
        self._parent = parent_actor
        self.velocity_range = 7.5 # m/s
        self.world = self._parent.get_world()
        self.debug = self.world.debug
        
        self.id_to_ignore = id_to_ignore
        self.h_fov = 35
        self.v_fov = 0.01
        self.min_distance = -1
        self.sliding_window_idx = 0
        self.points_per_second = 1500
        self.range = 100
        self.WIN_SIZE = 1500 # (should be same as number of points I think)
        self.print_min_distance = False
        self.update()

    def update(self):
        bp = self.world.get_blueprint_library().find('sensor.other.radar')
        bp.set_attribute('points_per_second' , str(self.points_per_second))
        bp.set_attribute('horizontal_fov', str(self.h_fov))
        bp.set_attribute('vertical_fov'  , str(self.v_fov))
        bp.set_attribute('range'         , str(self.range))
        self.min_distance = -1
        self.sliding_win_idx = 0
        self.min_win = np.zeros(self.WIN_SIZE, float)
        if self.sensor != None: 
            self.sensor.destroy()
        self.sensor = self.world.spawn_actor(
            bp,
            carla.Transform(
                carla.Location(x=2.8, z=1.0),
                carla.Rotation(pitch=0)),
            attach_to=self._parent)
        self.actor_to_ignore = None
        if self.id_to_ignore is not None and self.id_to_ignore != 0:
            self.actor_to_ignore = self.world.get_actor(self.id_to_ignore)
            if self.actor_to_ignore is None:
                print("warning ID specified for attack_id_to_ignore not found")
            #else:
            #    print("actor bounding box init", self.actor_to_ignore.bounding_box)

        # We need a weak reference to self to avoid circular reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(
            lambda radar_data: RadarSensor._Radar_callback(weak_self, radar_data))

    @staticmethod
    def _Radar_callback(weak_self, radar_data):
        self = weak_self()
        if not self:
            return
        # To get a numpy [[vel, altitude, azimuth, depth],...[,,,]]:
        # points = np.frombuffer(radar_data.raw_data, dtype=np.dtype('f4'))
        # points = np.reshape(points, (len(radar_data), 4))
        ignored_points = 0

        current_rot = radar_data.transform.rotation
        for detect in radar_data:
            azi = math.degrees(detect.azimuth)
            alt = math.degrees(detect.altitude)
            # TODO try without 0.25? otherwise might need 2 transforms to get point in bounding box
            # The 0.25 adjusts a bit the distance so the dots can
            # be properly seen
            #fw_vec = carla.Vector3D(x=detect.depth - 0.25)
            fw_vec = carla.Vector3D(x=detect.depth)
            trans = carla.Transform(
                carla.Location(),
                carla.Rotation(
                    pitch=current_rot.pitch + alt,
                    yaw=current_rot.yaw + azi,
                    roll=current_rot.roll))
            trans.transform(fw_vec)

            finalPoint = radar_data.transform.location + fw_vec
            if self.actor_to_ignore != None:
                if self.actor_to_ignore.bounding_box.contains(radar_data.transform.location + fw_vec, self.actor_to_ignore.get_transform()):
                    #endP = carla.Vector3D(x=50) #TODO read from radar param
                    #trans.transform(endP)
                    #testRayCast = self.world.cast_ray(radar_data.transform.location, radar_data.transform.location + endP)
                    #newPt = None
                    #for i in testRayCast:
                    #    if i.label != carla.libcarla.CityObjectLabel.NONE and i.label != carla.libcarla.CityObjectLabel.Vehicles:
                    #        newPt = i.location
                    #        break
                    #ignored_points += 1
                    #if newPt != None:
                    #    finalPoint = newPt
                    #else:
                    continue

            try: # this can be hit when switching from win_size of 1 back to 100 assume its just a timing thing TODO should probably remove this eventually
                 # but for now takes out a mostly benign radar thread crash (recovers after 1 frame without this)
                self.min_win[self.sliding_win_idx] = detect.depth*np.cos(detect.azimuth)*np.cos(detect.altitude)
                self.sliding_win_idx = (self.sliding_win_idx + 1) % self.WIN_SIZE
            except IndexError:
                pass

            def clamp(min_v, max_v, value):
                return max(min_v, min(value, max_v))

            norm_velocity = detect.velocity / self.velocity_range # range [-1, 1]
            r = int(clamp(0.0, 1.0, 1.0 - norm_velocity) * 255.0)
            g = int(clamp(0.0, 1.0, 1.0 - abs(norm_velocity)) * 255.0)
            b = int(abs(clamp(- 1.0, 0.0, - 1.0 - norm_velocity)) * 255.0)
            self.debug.draw_point(
                finalPoint,
                size=0.075,
                life_time=0.06,
                persistent_lines=False,
                color=carla.Color(r, g, b))

        if ignored_points > 0:
            print("affected points ", ignored_points, " out of ", len(radar_data))

        try:
            self.min_distance = int(np.min(self.min_win[self.min_win!=0])*100)
            if self.print_min_distance:
                print(self.min_distance, "cm")
        except ValueError:
            pass


def dotProd(lhs, rhs):
    return lhs.x*rhs.x+lhs.y*rhs.y+lhs.z*rhs.z

def magSqr(v):
    return v.x*v.x + v.y*v.y + v.z*v.z

def projAonB(a, b):
    return (dotProd(a,b)/magSqr(a))*a
# ==========
# -- custom lidar 
# ==========
class LidarSensor(object):
    def __init__(self, parent_actor, hud, mina, maxa, lidarRange, big_player, id_to_ignore=0):
        self.sensor = None
        self._parent = parent_actor
        self.velocity_range = 7.5 # m/s
        self.sensor = None
        self.world = self._parent.get_world()
        self.debug = self.world.debug
        self.big_player = big_player
        self.attach_height = DFLT_LIDAR_HEIGHT

        #self.range = 50
        self.points_per_second = 30000
        self.channels = 32
        self.horizontal_fov = 360
        self.rotation_frequency = 10
        self.upper_fov = 10
        self.lower_fov = -30
        self.id_to_ignore = id_to_ignore
        self.MIN_ANGLE = mina
        self.MAX_ANGLE = maxa
        self.MAX_RANGE = lidarRange

        self.update()
        self.image_w = hud.dim[0]
        self.image_h = hud.dim[1]
        self.fov = 90.0 # TODO theoretically could add in functionality to change this but by default camer has 90FOV
        self.focal = self.image_w / (2.0 * np.tan(self.fov * np.pi / 360.0))
        self.K = np.identity(3)
        self.K[0, 0] = self.K[1, 1] = self.focal
        self.K[0, 2] = self.image_w / 2.0
        self.K[1, 2] = self.image_h / 2.0

        # TODO code for colour 
        #from matplotlib import cm
        #self.VIRIDIS = np.array(cm.get_cmap('viridis').colors)
        #self.VID_RANGE = np.linspace(0.0, 1.0, self.VIRIDIS.shape[0])

    def update(self):
        bp = self.world.get_blueprint_library().find('sensor.lidar.ray_cast')
        self.attach_height = DFLT_LIDAR_HEIGHT if not self.big_player else BIG_PLAYER_LIDAR_HEIGHT
        if self.big_player and self.lower_fov < 0: # TODO only think need to change angle when above ground but might be wrong
            newA = math.degrees( math.atan( DFLT_LIDAR_HEIGHT/BIG_PLAYER_LIDAR_HEIGHT* math.tan(math.radians(90 + self.lower_fov)) ) )
            newA -= (90 + BIG_PLAYER_LIDAR_DEG_ADDITION)
            self.lower_fov = newA
            print("LiDAR for large vehicle raising height to", BIG_PLAYER_LIDAR_HEIGHT, "and changing lower fov to", newA)
        # TODO this will be x/y/z distance
        bp.set_attribute('range'             , str(self.MAX_RANGE))
        bp.set_attribute('points_per_second' , str(self.points_per_second))
        bp.set_attribute('channels'          , str(self.channels))
        bp.set_attribute('horizontal_fov'    , str(self.horizontal_fov))
        bp.set_attribute('rotation_frequency', str(self.rotation_frequency))
        bp.set_attribute('upper_fov'         , str(self.upper_fov))
        bp.set_attribute('lower_fov'         , str(self.lower_fov))
        if self.sensor != None: 
            self.sensor.destroy()
        self.sensor = self.world.spawn_actor(
            bp,
            carla.Transform(carla.Location(z=self.attach_height)),
            attach_to=self._parent
        )
        self.WIN_SIZE = int((self.points_per_second / self.rotation_frequency)/2)

        self.bl_min_win = np.zeros(self.WIN_SIZE, float)
        self.br_min_win = np.zeros(self.WIN_SIZE, float)
        self.bl_sliding_win_idx = 0
        self.br_sliding_win_idx = 0
        self.bl_min_dist = -1
        self.br_min_dist = -1
        self.actor_to_ignore = None
        if self.id_to_ignore is not None and self.id_to_ignore != 0:
            self.actor_to_ignore = self.world.get_actor(self.id_to_ignore)
            if self.actor_to_ignore is None:
                print("warning ID specified for attack_id_to_ignore not found")
        # We need a weak reference to self to avoid circular reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(
            lambda lidar_data: LidarSensor._Lidar_callback(weak_self, lidar_data))

    @staticmethod
    def _Lidar_callback(weak_self, lidar_data):
        self = weak_self()
        if not self:
            return

        ignored_points = 0
        upVec = lidar_data.transform.get_up_vector()
        #projSensor = projAonB(lidar_data.transform.location, upVec)
        #print(upVec, lidar_data.transform.location, projSensor)
        for detect in lidar_data:
            # need this so fill the min dist buffers properly instead of just skipping everything
            # otherwise min dist is too "sticky" and doesn't represent full sweep anymore
            drawPoint = True
            #projUp = projAonB(detect.point, upVec)
            #NOTE these need to be before the transform.transform line here detect.point is relative to sensor after it is global xyz
            vec = carla.Vector3D(x=detect.point.x*upVec.x, y=detect.point.y*upVec.y, z=detect.point.z*upVec.z)
            mag = math.sqrt(magSqr(vec))
            if mag > self.attach_height - 0.8: # TODO think this correlates to needs to be 80cm above ground (sensor is default 2.8m)
                drawPoint = False
            #ignoring Z component here as just want XY plane
            #TODO this calculation should also involve up vec no? want orthogonal vector to up to get angle of XY plane?
            #else this won't work properly on hills best guess tho need to check alg is -1-up.x, etc. so on flat ground take full value of XY 0 for Z
            length = math.sqrt(detect.point.x*detect.point.x + detect.point.y*detect.point.y)
            angle = math.degrees(math.atan2(detect.point.y, detect.point.x))
            lidar_data.transform.transform(detect.point)
            if self.actor_to_ignore != None:
                if self.actor_to_ignore.bounding_box.contains(detect.point, self.actor_to_ignore.get_transform()):
                    ignored_points += 1
                    drawPoint = False
            absAngle = abs(angle)
            if absAngle < self.MIN_ANGLE or absAngle > self.MAX_ANGLE:
                drawPoint = False
            if drawPoint:
                self.debug.draw_point(
                    #lidar_data.transform.transform(detect.point),
                    detect.point,
                    size=0.075,
                    life_time=0.06,
                    persistent_lines=False
                    #,
                    #color=carla.Color(
                    #    (int)(np.interp(detect.intensity, self.VID_RANGE, self.VIRIDIS[:, 0]) * 255.0),
                    #    (int)(np.interp(detect.intensity, self.VID_RANGE, self.VIRIDIS[:, 1]) * 255.0),
                    #    (int)(np.interp(detect.intensity, self.VID_RANGE, self.VIRIDIS[:, 2]) * 255.0)
                    #)
                )
            if angle < 0:
                self.bl_min_win[self.bl_sliding_win_idx] = length if drawPoint else 0
                self.bl_sliding_win_idx = (self.bl_sliding_win_idx + 1) % self.WIN_SIZE
            else:
                self.br_min_win[self.br_sliding_win_idx] = length if drawPoint else 0
                self.br_sliding_win_idx = (self.br_sliding_win_idx + 1) % self.WIN_SIZE
        try:
            self.br_min_dist = int(np.min(self.br_min_win[self.br_min_win!=0])*100)
            self.bl_min_dist = int(np.min(self.bl_min_win[self.bl_min_win!=0])*100)
            #print("backleft min", self.bl_min_dist, "cm; backright", self.br_min_dist, "cm")
        except ValueError:
            pass
        if ignored_points > 0:
            print("Skipped ", ignored_points, " out of ", len(lidar_data))



# ==============================================================================
# -- CameraManager -------------------------------------------------------------
# ==============================================================================


class CameraManager(object):
    def __init__(self, parent_actor, hud, gamma_correction):
        self.sensor = None
        self.surface = None
        self._parent = parent_actor
        self.hud = hud
        self.recording = False
        bound_y = 0.5 + self._parent.bounding_box.extent.y
        Attachment = carla.AttachmentType
        self._camera_transforms = [
            (carla.Transform(carla.Location(x=-5.5, z=2.5), carla.Rotation(pitch=8.0)), Attachment.SpringArm),
            (carla.Transform(carla.Location(x=1.6, z=1.7)), Attachment.Rigid),
            (carla.Transform(carla.Location(x=5.5, y=1.5, z=1.5)), Attachment.SpringArm),
            (carla.Transform(carla.Location(x=-8.0, z=6.0), carla.Rotation(pitch=6.0)), Attachment.SpringArm),
            (carla.Transform(carla.Location(x=-1, y=-bound_y, z=0.5)), Attachment.Rigid)]
        self.transform_index = 1
        self.sensors = [
            ['sensor.camera.rgb', cc.Raw, 'Camera RGB', {}],
            ['sensor.camera.depth', cc.Raw, 'Camera Depth (Raw)', {}],
            ['sensor.camera.depth', cc.Depth, 'Camera Depth (Gray Scale)', {}],
            ['sensor.camera.depth', cc.LogarithmicDepth, 'Camera Depth (Logarithmic Gray Scale)', {}],
            ['sensor.camera.semantic_segmentation', cc.Raw, 'Camera Semantic Segmentation (Raw)', {}],
            ['sensor.camera.semantic_segmentation', cc.CityScapesPalette,
                'Camera Semantic Segmentation (CityScapes Palette)', {}],
            ['sensor.lidar.ray_cast', None, 'Lidar (Ray-Cast)', {}],
            ['sensor.camera.dvs', cc.Raw, 'Dynamic Vision Sensor', {}],
            ['sensor.camera.rgb', cc.Raw, 'Camera RGB Distorted',
                {'lens_circle_multiplier': '3.0',
                'lens_circle_falloff': '3.0',
                'chromatic_aberration_intensity': '0.5',
                'chromatic_aberration_offset': '0'}]]
        world = self._parent.get_world()
        bp_library = world.get_blueprint_library()
        for item in self.sensors:
            bp = bp_library.find(item[0])
            if item[0].startswith('sensor.camera'):
                bp.set_attribute('image_size_x', str(hud.dim[0]))
                bp.set_attribute('image_size_y', str(hud.dim[1]))
                if bp.has_attribute('gamma'):
                    bp.set_attribute('gamma', str(gamma_correction))
                for attr_name, attr_value in item[3].items():
                    bp.set_attribute(attr_name, attr_value)
            elif item[0].startswith('sensor.lidar'):
                bp.set_attribute('range', '50')
            item.append(bp)
        self.index = None

    def toggle_camera(self):
        self.transform_index = (self.transform_index + 1) % len(self._camera_transforms)
        self.set_sensor(self.index, notify=False, force_respawn=True)

    def set_sensor(self, index, notify=True, force_respawn=False):
        index = index % len(self.sensors)
        needs_respawn = True if self.index is None else \
            (force_respawn or (self.sensors[index][2] != self.sensors[self.index][2]))
        if needs_respawn:
            if self.sensor is not None:
                self.sensor.destroy()
                self.surface = None
            self.sensor = self._parent.get_world().spawn_actor(
                self.sensors[index][-1],
                self._camera_transforms[self.transform_index][0],
                attach_to=self._parent,
                attachment_type=self._camera_transforms[self.transform_index][1])
            # We need to pass the lambda a weak reference to self to avoid
            # circular reference.
            #print(self.sensors[index][-1], self.transform_index)
            weak_self = weakref.ref(self)
            self.sensor.listen(lambda image: CameraManager._parse_image(weak_self, image))
        if notify:
            self.hud.notification(self.sensors[index][2])
        self.index = index

    def next_sensor(self):
        self.set_sensor(self.index + 1)

    def toggle_recording(self):
        self.recording = not self.recording
        self.hud.notification('Recording %s' % ('On' if self.recording else 'Off'))

    def render(self, display):
        if self.surface is not None:
            display.blit(self.surface, (0, 0))

    @staticmethod
    def _parse_image(weak_self, image):
        self = weak_self()
        if not self:
            return
        if self.sensors[self.index][0].startswith('sensor.lidar'):
            points = np.frombuffer(image.raw_data, dtype=np.dtype('f4'))
            if points.shape[0] % 3 != 0:
                points = points[0:points.shape[0]-(points.shape[0] % 3)]
            points = np.reshape(points, (int(points.shape[0] / 3), 3))

            lidar_data = np.array(points[:, :2])
            lidar_data *= min(self.hud.dim) / 100.0
            lidar_data += (0.5 * self.hud.dim[0], 0.5 * self.hud.dim[1])
            lidar_data = np.fabs(lidar_data)  # pylint: disable=E1111
            lidar_data = lidar_data.astype(np.int32)
            lidar_data = np.reshape(lidar_data, (-1, 2))
            lidar_img_size = (self.hud.dim[0], self.hud.dim[1], 3)
            lidar_img = np.zeros((lidar_img_size), dtype=np.uint8)
            lidar_img[tuple(lidar_data.T)] = (255, 255, 255)
            self.surface = pygame.surfarray.make_surface(lidar_img)
        elif self.sensors[self.index][0].startswith('sensor.camera.dvs'):
            # Example of converting the raw_data from a carla.DVSEventArray
            # sensor into a NumPy array and using it as an image
            dvs_events = np.frombuffer(image.raw_data, dtype=np.dtype([
                ('x', np.uint16), ('y', np.uint16), ('t', np.int64), ('pol', np.bool)]))
            dvs_img = np.zeros((image.height, image.width, 3), dtype=np.uint8)
            # Blue is positive, red is negative
            dvs_img[dvs_events[:]['y'], dvs_events[:]['x'], dvs_events[:]['pol'] * 2] = 255
            self.surface = pygame.surfarray.make_surface(dvs_img.swapaxes(0, 1))
        else:
            image.convert(self.sensors[self.index][1])
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
        if self.recording:
            image.save_to_disk('_out/%08d' % image.frame)


# ==============================================================================
# -- game_loop() ---------------------------------------------------------------
# ==============================================================================
def route_agent(world, agent, set_destination=True):
    spawn_points = world.map.get_spawn_points()
    random.shuffle(spawn_points)
    if spawn_points[0].location != world.player.get_location():
        destination = spawn_points[0].location
    else:
        destination = spawn_points[1].location
    # This seems weird maybe bug/unintentional in CARLA agent code
    # but set destination if don't provide a start point will clear the queue except for the first point which is retained (which breaks turning off autopilot and then rerouting)
    # if do provide a start point it will get ignored and just use vehicle's location but not clear the queue 
    # this seems backwards to me but either way fixed by clearing queue and giving a start location
    agent.get_local_planner()._waypoints_queue.clear()
    agent.set_destination(destination, world.player.get_location())
    return destination

def spawn_agent(args, world):
    agent = BehaviorAgent(world.player, behavior=args.behavior)
    spawn_points = world.map.get_spawn_points()
    random.shuffle(spawn_points)
    if spawn_points[0].location != world.player.get_location():
        destination = spawn_points[0].location
    else:
        destination = spawn_points[1].location
    agent.set_destination(destination)
    return agent

def respawn_agent(args, agent, world):
    # agent now has many seperate references to vehicle all of witch need to be updated
    # this is done to preserve the waypoint queue / route when changing vehicle
    agent._vehicle = world.player
    agent.get_local_planner()._vehicle = world.player
    agent.get_local_planner()._vehicle_controller._vehicle = world.player
    agent.get_local_planner()._vehicle_controller._lon_controller._vehicle = world.player
    agent.get_local_planner()._vehicle_controller._lat_controller._vehicle = world.player

# TODO doing this way too much
g_pasta_control = carla.VehicleControl()
g_pasta_rpm     = 0
g_pasta_kmh     = 0 
g_pasta_gear = 1
g_pasta_ud_gear = 1
g_pasta_front_lights = carla.VehicleLightState.NONE
g_external_gear_idx = 0
def handle_pasta_sock(sock, controller, world):
    control = carla.VehicleControl()
    control.manual_gear_shift = True
    rpm = 0
    kmh = 0
    gear = 1
    last_ignition = 0
    last_gear = 0
    while True:
        try:
            inputData = sock.recv(1024)
        except socket.timeout:
            inputData = None
        if inputData == None:
            continue
        control.reverse = False
        # TODO this has a lot of overlap with data in (though not 100%) can make this a common func?
        # TODO need to swap command values for report ones split IDMap into report and command Map

        if inputData == b"kill":
            global g_quit
            g_quit = True
            return 


def update_hud(hud):
    global                g_pasta_control, g_pasta_rpm, g_pasta_kmh, g_pasta_gear, g_pasta_front_lights
    hud.set_pasta_control(g_pasta_control, g_pasta_rpm, g_pasta_kmh, g_pasta_gear, g_pasta_front_lights)

def game_loop(args):
    pygame.init()
    pygame.font.init()
    world = None
    tot_target_reached = 0
    num_min_waypoints = 21

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(2.0)

        try:
            display = pygame.display.set_mode(
                (args.width, args.height),
                pygame.HWSURFACE | pygame.DOUBLEBUF | pygame.RESIZABLE)
        except Exception as e:
            print("Could not create the pygame window:", e)
            quit()

        hud = HUD(args.width, args.height, args.disable_light_state_display)
        try:
            world = World(client.get_world(), hud, args)
        except RuntimeError as e:
            print("No response from CARLA server:", e)
            quit()

        send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        controller = KeyboardControl(world, args.autopilot, args.controller, send_sock, (args.can_host, args.can_port))

        pasta_rec_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            pasta_rec_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        except AttributeError:
            pass
        pasta_rec_sock.setblocking(True)
        pasta_rec_sock.bind((args.manual_control_ip, args.manual_control_port))
        pasta_rec_sock.settimeout(1)
        pasta_rec_hud_thread = threading.Thread(target = handle_pasta_sock, args = [pasta_rec_sock, controller, world])
        pasta_rec_hud_thread.setDaemon(True) # kill this when parent dies
        pasta_rec_hud_thread.start()

        # set up stealth / sensor ignored car
        if args.attack_add_stealth_car:
            actor = world.world.get_blueprint_library().filter("vehicle.*")
            filteredLibs = list(itertools.chain.from_iterable(actor))
            finalLibs = []

            # remove any non vehicles and motorcycles
            for i in actor:
                try:
                    numWheels = i.get_attribute("number_of_wheels")
                    if numWheels.as_int() > 2:
                        finalLibs.append(i)
                except:
                    pass

            blueprint = random.choice(finalLibs)

            spawn_points = world.map.get_spawn_points()
            if spawn_points:
                spawn_point = random.choice(spawn_points)
                minDist = 999
                loc = world.player.get_transform().location
                for s in spawn_points:
                    dist = s.location.distance(loc)
                    if dist < minDist and dist > 2:
                        minDist = dist
                        spawn_point = s
            else:
                spawn_point = carla.Transform()
            world.stealth_car = world.world.try_spawn_actor(blueprint, spawn_point)
            world.stealth_car.set_autopilot(True)
            world.id_ignore_sensor = world.stealth_car.id


        agent = spawn_agent(args, world)

        # need to do a fake run_step as queue is updated after first one 
        agent._update_information()
        agent.run_step()
        
        # sometimes random path gives us a very short path
        qLen = len(agent.get_local_planner()._waypoints_queue)
        while qLen < num_min_waypoints:
            route_agent(world, agent)
            qLen = len(agent.get_local_planner()._waypoints_queue)

        display_goal = agent.get_local_planner()._waypoints_queue[-1][0].transform.location

        clock = pygame.time.Clock()
        while True:
            clock.tick_busy_loop(60)
            global g_respawn_agent

            if not g_respawn_agent:
                # if args.agent == "Behavior": TODO intentionally leaving this here if want to add back agen
                agent._update_information()
            # Set new destination when target has been reached
            global g_reroute_agent, g_reached_goal
            if g_reroute_agent:
                g_reroute_agent = False
                g_reached_goal  = False

                route_agent(world, agent)
                qLen = len(agent.get_local_planner()._waypoints_queue)
                while qLen < num_min_waypoints:
                    route_agent(world, agent)
                    qLen = len(agent.get_local_planner()._waypoints_queue)

                display_goal    = agent.get_local_planner()._waypoints_queue[-1][0].transform.location
            pts_left = (len(agent.get_local_planner()._waypoints_queue))
            if not g_reached_goal and pts_left <= 0:
                g_reached_goal = True
                tot_target_reached += 1
                world.hud.notification("The target has been reached " +
                                        str(tot_target_reached) + " times. Stopping Autopillot", seconds=4.0)

            if agent.get_local_planner()._waypoints_queue:
                auto_pilot_next = agent.get_local_planner()._waypoints_queue[0][0].transform.location
            if controller.parse_events(client, world, clock, args, agent):
                g_send_mutex.acquire() # about to quit so just grab this, never releasing, to prevent sending with a dead actor
                return

            if g_quit:
                return

            # send mode (every frame?)
            send_sock.sendto(bytes("mod-"+str(g_mode), 'ascii'), world.din_addr)
            send_sock.sendto(bytes("mod-"+str(g_mode), 'ascii'), world.can_addr)

            #TODO does this actually help looks like kind of but not fixed with this
            if g_changing_mode:
                world.world.wait_for_tick()

            if g_respawn_agent:
                respawn_agent(args, agent, world)
                g_respawn_agent = False

            global g_window_resize_event
            global g_window_resize_event_size
            if g_window_resize_event:
                display.fill((0, 0, 0))
                display = pygame.display.set_mode(
                   (g_window_resize_event_size[0], g_window_resize_event_size[1]),
                    pygame.HWSURFACE | pygame.DOUBLEBUF | pygame.RESIZABLE)
                hud = HUD(g_window_resize_event_size[0], g_window_resize_event_size[1], args.disable_light_state_display)
                world.set_hud(hud)
                update_hud_sensor(world)
                g_window_resize_event = False
            hud.set_autopilot_targets(display_goal, auto_pilot_next, pts_left)
            update_hud(hud)
            world.tick(clock)
            world.render(display)
            pygame.display.flip()

    finally:

        if args.send_kill_on_quit:
            send_sock.sendto(bytes("kill", 'ascii'), world.can_addr)
            send_sock.sendto(bytes("kill", 'ascii'), world.din_addr)

        if (world and world.recording_enabled):
            client.stop_recorder()

        if world is not None:
            if world.stealth_car is not None:
                # need to kill the stealth car about to exit
                # NOTE not in destroy method need to kill sesnsors to support switching vehicles and such
                world.stealth_car.destroy()
            world.destroy()

        pygame.quit()


# ==============================================================================
# -- main() --------------------------------------------------------------------
# ==============================================================================


def main():
    argparser = argparse.ArgumentParser(
        description='CARLA Manual Control Client')
    argparser.add_argument(
        '-v', '--verbose',
        action='store_true',
        dest='debug',
        help='print debug information')
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '--autopilot',
        action='store_true',
        help='enable autopilot')
    argparser.add_argument(
        '-b', '--behavior', type=str,
        choices=["cautious", "normal", "aggressive"],
        help='Choose one of the possible agent behaviors (default: normal) ',
        default='normal')
    argparser.add_argument(
        '--res',
        metavar='WIDTHxHEIGHT',
        default='1280x720',
        help='window resolution (default: 1280x720)')
    argparser.add_argument(
        '--filter',
        metavar='PATTERN',
        default='vehicle.*',
        help='actor filter (default: "vehicle.*")')
    argparser.add_argument(
        '--rolename',
        metavar='NAME',
        default='hero',
        help='actor role name (default: "hero")')
    argparser.add_argument(
        '--gamma',
        default=2.2,
        type=float,
        help='Gamma correction of the camera (default: 2.2)')
    argparser.add_argument(
        '--can_port',
        metavar='P',
        default=3000,
        type=int,
        help='UDP port to listen to (default: 3000)')
    argparser.add_argument(
        '--can_host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '--data_in_port_direct',
        default=3001,
        type=int,
        help='UDP port to send actor ID to (default: 3001)')
    argparser.add_argument(
        '--data_in_port',
        default=3002,
        type=int,
        help='UDP port to send actor ID to (default: 3002)')
    argparser.add_argument(
        '--data_in_host',
        default='127.0.0.1',
        help='IP of the data in server (default: 127.0.0.1)')
    argparser.add_argument(
        '--manual_control_port',
        type=int,
        default=3003,
        help='UDP port to send data from PASTA to the HUD (default: 3003)')
    argparser.add_argument(
        '--manual_control_ip',
        default='127.0.0.1',
        help='IP to listen to (default: 127.0.0.1)')
    argparser.add_argument(
        '--exu_id',
        default='EXUD_ID.json',
        help='Path to file containing EXU / EXD IDs for messages (default EXUD_ID.json in current directory)'
    )
    argparser.add_argument(
       '--debug_auto_waypoint',
        dest='debug_auto_waypoint', 
        action='store_true',
        default=False,
        help='Display target point for auto agent'
    )
    argparser.add_argument(
       '--apply_control',
        dest='apply_control',
        action='store_true',
        default=False,
        help='If set will apply vehicle control here rather than in sepearte data in module.' 
    )
    argparser.add_argument(
       '--debug_controller',
        dest='debug_controller', 
        action='store_true',
        default=False,
        help='If set will print controller event messages.' 
    )
    argparser.add_argument(
        '-c', '--controller', type=str,
        dest='controller',
        choices=["Xbox", 'DrivingForce GT'],
        help='Choose one of the possible controllers (default: DrivingForce GT) ',
        default='DrivingForce GT')
    argparser.add_argument(
       '--disable_light_state_display',
        action='store_true',
        default=False,
        help='Enables the light state display on the HUD (textual display of which lights are currently on. Default:Off).' 
    )
    argparser.add_argument(
       '--send_kill_on_quit',
        action='store_true',
        default=False,
        help='Send a message on quitting which will cause the connected can_udp_server and data_in programs to also exit. (Default:Off).' 
    )
    argparser.add_argument(
        '--mode',
        default=0,
        type = int,
        choices=[0,1,2,3,4,6,8],
        help='Mode to opearate in see main.py for full details.'
    )
    argparser.add_argument(
        '--available_modes',
        default=0,
        type = int,
        nargs='+',
        choices=[0,1,2,3,4,6,8],
        help='Available modes can switch to.'
    )
    argparser.add_argument(
       '--attack_id_to_ignore',
        dest='attack_id_to_ignore', 
        type=int,
        help='Causes radar to ignore actor with given ID.'
    )
    argparser.add_argument(
       '--attack_add_stealth_car',
        action='store_true',
        default=False,
        help='Creates a 2nd autopilot car on manual_control launch which will be ignored by radar/LiDAR'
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
    args = argparser.parse_args()

    args.width, args.height = [int(x) for x in args.res.split('x')]

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)

    logging.info('listening to server %s:%s', args.host, args.port)

    global g_mode
    g_mode = args.mode

    print(__doc__)

    try:

        game_loop(args)

    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')


if __name__ == '__main__':

    main()
