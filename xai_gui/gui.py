from enum import Enum
from tkinter import *
from tkinter import font
from tkinter import filedialog
import sys
import glob
import serial 
import socket
import threading
import time
import subprocess
import json
import os
import signal
from datetime import datetime
# TODO maybe silly to use the new terminal things when kind of locked into xterm with the logging
from common import ErrorCode, LINUX_NEW_TERMINAL_CMD, LINUX_NEW_TERMINAL_ARG
import re
import time


try:
    sys.path.append(glob.glob(os.path.join(sys.path[0],'carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64')))[0])
except IndexError:
    pass
import carla

CARLA_VERSION = ""
# try to automatically get version string
try:
    potEgg = glob.glob(os.path.join(sys.path[0],'carla/dist/carla-*'))
    CARLA_VERSION = re.compile(".*carla-(\d+\.\d+\.\d+).*").match(potEgg[0]).groups()[0]
except:
    pass

MODE_STRS     = ["Manual Control", "Autoware"]
DFLT_MODE_STR = MODE_STRS[0]
DFLT_MODE     = 0
TOWN_STRS     = ['Town01']
DFLT_TOWN_STR = TOWN_STRS[0]
DFLT_TOWN     = 0
NPC_VEC_MAX   = 10
NPC_PED_NAX   = 50

# Default ROS topics for rosbag recording
SPAWN_TOPIC = "/carla/spawn"
LOC_TOPIC = "/localization/kinematic_state"
VEL_TOPIC = "/vehicle/status/velocity_status"
ML_TOPIC = "/perception/object_recognition/objects"
CMD_VEL_TOPIC = "/api/control/command/velocity"
CMD_ACC_TOPIC = "/api/control/command/acceleration"
MAX_VEL_TOPIC = "/planning/scenario_planning/max_velocity"
CAMERA_TOPIC = "/sensing/camera/camera0/image_rect_color_attack"

DEFAULT_ROS_TOPICS = ",".join([
    SPAWN_TOPIC, LOC_TOPIC, VEL_TOPIC, ML_TOPIC,
    CMD_VEL_TOPIC, CMD_ACC_TOPIC, MAX_VEL_TOPIC, CAMERA_TOPIC
])

DOCKER_RUN_CMD = (
    "docker run -it --net=host --gpus=all "
    "--env=\"DISPLAY\" "
    "-e ROS_LOCALHOST_ONLY=\"1\" "
    "--volume=\"/tmp/.X11-unix:/tmp/.X11-unix:rw\" "
    "--volume=\"$HOME/rosbags:/root/rosbags\" "
    "--volume=\"$HOME/logs:/root/logs\" "
    "--rm "
    "--env=\"NVIDIA_DRIVER_CAPABILITIES=all\" "
    "--device /dev/dri:/dev/dri "
    "{autowareImage} /bin/bash -li -c \"/root/run_exploration_mode_ros2.sh\""
)
DOCKER_API_SERV_CMD = """while [ -z "`docker container ls  | grep {autowareImage} | awk '{{print $1}}'`" ]; do     sleep 2; done; docker exec -it $(docker container ls  | grep {autowareImage} | awk '{{print $1}}') /bin/bash -li -c "/root/startServers.sh" """
DOCKER_STOP_CMD     = """docker kill $(docker container ls  | grep {autowareImage} | awk '{{print $1}}') """ # no wait here as if killing don't care if already dead
# TODO do we want sim-time in this? reading description think yes based on the fact bridge uses this
DOCKER_ROS_BAG_START_CMD  = """docker exec -it $(docker container ls  | grep {autowareImage} | awk '{{print $1}}')  /bin/bash -li -c 'nohup ros2 bag record --use-sim-time --output /root/rosbags/{bagName} {rosBagArgs} > rosbag.log 2>&1 & echo $! | tee /tmp/rosbag.pid; tail -f rosbag.log' """
DOCKER_ROS_BAG_STOP_CMD  = """docker exec -it $(docker container ls  | grep {autowareImage} | awk '{{print $1}}')  /bin/bash -c 'kill $(cat /tmp/rosbag.pid)' """
DOCKER_XAI_ANALYSIS_CMD = "marimo run externals/xai-analysis/log_analysis.py"
# Backtrace (RCA) - runs inside Docker (needs ROS2 libs)
DOCKER_BACKTRACE_SCRIPT = (
    "python3 /llm-analysis/externals/llm-anaylysis/rca.py --bag /root/rosbags/{bagName} --output /root/logs/{bagName}_rca.log"
)
DOCKER_BACKTRACE_CMD = (
    "CONTAINER=$(docker container ls | grep {autowareImage} | awk '{{print $1}}'); "
    "if [ -n \"$CONTAINER\" ]; then "
    "docker exec -it $CONTAINER /bin/bash -c '" + DOCKER_BACKTRACE_SCRIPT + "'; "
    "else "
    "docker run -it --net=host "
    "--volume=\"$HOME/rosbags:/root/rosbags\" "
    "--volume=\"$PWD:/llm-analysis\" "
    "--volume=\"$HOME/logs:/root/logs\" "
    "--rm "
    "{autowareImage} /bin/bash -c '" + DOCKER_BACKTRACE_SCRIPT + "'; "
    "fi"
)
# LLM analysis - runs on host (uses Ollama on host)
# Command is constructed dynamically in run_llm_analysis() based on selected rca.log

def is_port_in_use(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0

class TopicSetting(Enum):
    INCLUDE = "Include Topics"
    EXCLUDE = "Include All Except Topics"

class GUI:
    def __init__(self, root):
        def on_closing():
            # Clean up resources, threads, files, etc.
            self.stop()
            self.root.destroy()   # Actually close the window

        self.root = root
        self.root.protocol("WM_DELETE_WINDOW", lambda: on_closing())
        self.mode = DFLT_MODE
        self.enable_autoware = False
        self.availablePorts = []
        self.stop_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.running = False
        self.rosBagRunning = False
        self.changing_map = False
        self.log_on = BooleanVar()
        self.stealth_car = BooleanVar()
        self.autoAPIServ = BooleanVar()
        self.autoAPIServ.set(True)
        self.autowareLogToFile = BooleanVar()
        self.autowareLogToFile.set(True)
        self.autowareImageVar = StringVar()
        self.autowareImageVar.set("fixstars.com:peppar-xai-devel-cuda")
        self.autowareRosBagTopics = StringVar()
        self.autowareRosBagTopics.set(DEFAULT_ROS_TOPICS)
        self.autowareRosBagTopicsInclude = BooleanVar()
        self.autowareRosBagTopicsInclude.set(True)
        self.disableLS = BooleanVar()
        self.disableLS.set(True)
        self.modeVar = StringVar()
        self.modeVar.set(DFLT_MODE_STR)
        self.townVar = StringVar()
        self.townVar.set(DFLT_TOWN_STR)
        self.filterVar = StringVar()
        self.filterVar.set("vehicle.*")
        self.NVar = StringVar()
        self.NVar.set(str(0))
        self.WVar = StringVar()
        self.WVar.set(str(0))
        self.lidarMinVar = StringVar()
        self.lidarMinVar.set("90.0")
        self.lidarMaxVar = StringVar()
        self.lidarMaxVar.set("157.5")
        self.lidarRangeVar = StringVar()
        self.lidarRangeVar.set("60.0")
        self.radarHFoVVar = StringVar()
        self.radarHFoVVar.set("35.0")
        self.radarVFoVVar = StringVar()
        self.radarVFoVVar.set("0")
        self.radarMinAlertVar = StringVar()
        self.radarMinAlertVar.set("2.0")
        self.carlaServerProcess = None
        self.scan_lock = threading.Lock()

        self.topFrame = Frame(self.root)
        self.topFrame.grid(row = 0, column = 0, sticky= "NESW")
        self.configWindow = None

        self.modeLabel       = Label      (self.topFrame, text = "Mode Selection")
        self.labelFont = font.Font(self.modeLabel, self.modeLabel.cget("font"))
        self.labelFont.configure(underline=True)
        self.modeLabel.configure(font=self.labelFont)

        self.controlsLabel   = Label      (self.topFrame, text = "Controls", font=self.labelFont)
        self.modeBox         = OptionMenu (self.topFrame, self.modeVar, *MODE_STRS, command=self.set_mode)
        self.configureButton = Button     (self.topFrame, text="Config", command=self.create_configWindow)
        self.startButton     = Button     (self.topFrame, text="Start", state=NORMAL, command=self.start)
        self.stopButton      = Button     (self.topFrame, text="Stop", state=DISABLED, command=self.stop)
        self.error_label     = Label      (self.topFrame, text="", fg='#f00')
        self.show_log_button = Checkbutton(self.topFrame, text='Show Log',variable=self.log_on, onvalue=True, offvalue=False, command=self.show_log)

        self.rosBagButton = Button     (self.topFrame, text="ROS Bag", state=NORMAL, command=self.create_rosbag_window)
        self.rosBagWindow = None

        self.analysisButton = Button   (self.topFrame, text="Start Analysis", state=NORMAL, command=self.start_analysis)
        self.analysisWindow = None
        self.xaiAnalysisProc = None

        self.log_text = Text(self.root, wrap=WORD)

        self.modeLabel      .grid(row = 0, column = 0, sticky="W")
        self.modeBox        .grid(row = 1, column = 0, rowspan = 2, sticky="W")
        self.show_log_button.grid(row = 3, column = 0, sticky="W")

        self.topFrame.columnconfigure(1, minsize=80)
        self.controlsLabel  .grid(row = 0, column = 1, sticky = "E")
        self.startButton    .grid(row = 1, column = 1, sticky = "E")
        self.stopButton     .grid(row = 1, column = 2, padx = 10)
        self.configureButton.grid(row = 1, column = 3)
        self.rosBagButton   .grid(row = 1, column = 4, padx = 10, sticky = "E")
        self.analysisButton .grid(row = 1, column = 5, padx = 10, sticky = "E")
        self.error_label    .grid(row = 3, column = 1, columnspan = 30, sticky = "WE")

        self.carlaServerLoc = StringVar(self.root)
        if os.path.exists(os.path.expanduser("~/carla/CarlaUE4.sh")): # need this or GUI fails to launch if server is somewhere else
            self.carlaServerLoc.set(os.path.expanduser("~/carla/CarlaUE4.sh"))

        self.carlaProc     = None
        self.autowareShell = None
        self.apiServShell  = None
        self.spawnNPCproc  = None
        self.rosBagProc    = None

        self.root.columnconfigure(0, minsize=350)

        self.configDict = {}
        # Always add new things to bottom here so if fail from not being in save file doesn't matter
        try:
            with open(os.path.join(sys.path[0], 'GUI_Config.json'), 'r') as file:
                data = file.read()
            self.configDict = json.loads(data)
            self.filterVar.set        (self.configDict['filter'])
            self.disableLS.set        (self.configDict['disableLS'])
            self.autowareLogToFile.set(self.configDict['autowareLogToFile'])
            self.autoAPIServ.set      (self.configDict['autoAPIServ'])
            self.autowareImageVar.set (self.configDict['autowareImageVar'])
            self.carlaServerLoc.set   (self.configDict['carlaServer'])
            self.townVar.set          (self.configDict['town'])
            self.stealth_car.set      (self.configDict['stealthCar'])
            self.autowareRosBagTopics.set(self.configDict['autowareRosBagTopics'])
            self.autowareRosBagTopicsInclude.set(self.configDict['autowareRosBagTopicsInclude'])
            try:
                n = int(self.configDict['npcVec'])
                if n < 0:
                    self.NVar.set("0")
                elif n > NPC_VEC_MAX:
                    self.NVar.set(str(NPC_VEC_MAX))
                else:
                    self.NVar.set  (self.configDict['npcVec'])
            except ValueError:
                self.NVar.set("0")

            try:
                w = int(self.configDict['npcWlk'])
                if w < 0:
                    self.WVar.set("0")
                elif w > NPC_PED_NAX:
                    self.WVar.set(str(NPC_PED_NAX))
                else:
                    self.WVar.set  (self.configDict['npcWlk'])
            except ValueError:
                self.WVar.set("0")

            self.lidarMinVar.set     (self.configDict['lidarMin'])
            self.lidarMaxVar.set     (self.configDict['lidarMax'])
            self.lidarRangeVar.set   (self.configDict['lidarRange'])
            self.radarHFoVVar.set    (self.configDict['radarHFoV'])
            self.radarVFoVVar.set    (self.configDict['radarVFoV'])
            self.radarMinAlertVar.set(self.configDict['radarRange'])
        except Exception as e:
            print("Could not read all of GUI_Config.json file.", e)

    def show_log(self):
        if self.log_on.get():
            self.log_text.grid(row=10, column=0, columnspan=4, sticky="W")
        else:
            self.log_text.grid_forget()

    def get_towns(self):
        server = '127.0.0.1'
        try:
            client = carla.Client(server, 2000)
            client.set_timeout(1)
            maps = client.get_available_maps()
            # carla will give /game/maps/town.... but will accept just town which is more convenient for saving
            maps = [i.split('/')[-1] if '/' in i else i for i in maps]
            maps.sort()
            return maps
        except Exception as e:
            pass # couldn't get maps which is fine just use defaults

    def rosbag_start(self):
        self.rosBagStartButton.configure(state=DISABLED)
        self.rosBagStopButton.configure(state=NORMAL)
        self.rosBagRunning = True

        topicList = self.rosbagLB_to_topic_list()
        outputArgs =''
        if self.autowareRosBagTopicsInclude.get():
            topicList = self.rosbagLB_to_topic_list().replace(",", " ")
            outputArgs = f'{topicList}'
        else:
            exclude_pattern = topicList.replace(",", "|")
            outputArgs = f'-a -x "{exclude_pattern}"'

        # Get custom rosbag name or use default timestamp
        custom_name = self.rosBagNameVar.get().strip()
        if custom_name:
            bag_name = custom_name
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            bag_name = f"rosbag2_{timestamp}"

        # Format the command with custom name
        cmd = DOCKER_ROS_BAG_START_CMD.format(
            autowareImage=self.autowareImageVar.get(),
            rosBagArgs=outputArgs,
            bagName=bag_name
        )

        # TODO need to test this but pain to do so
        #print(cmd)
        self.rosBagProc = subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'Ros Bag', '-hold', LINUX_NEW_TERMINAL_ARG, cmd])

    def rosbag_stop(self):
        if hasattr(self, 'rosBagStartButton') and self.rosBagStartButton.winfo_exists():
            if self.running:
                self.rosBagStartButton.configure(state=NORMAL)
            else:
                self.rosBagStartButton.configure(state=DISABLED)
        if hasattr(self, 'rosBagStopButton') and self.rosBagStopButton.winfo_exists():
            self.rosBagStopButton.configure(state=DISABLED)
        self.rosBagRunning = False

        if self.rosBagProc:
            # Kill the ROS bag process inside the Docker container using SIGINT
            try:
                container_id_cmd = f"docker container ls | grep {self.autowareImageVar.get()} | awk '{{print $1}}'"
                container_id = subprocess.check_output(container_id_cmd, shell=True).decode().strip()
                if container_id:
                    subprocess.run(DOCKER_ROS_BAG_STOP_CMD.format(autowareImage=self.autowareImageVar.get()), shell=True, stderr=subprocess.DEVNULL)
                    time.sleep(2)
            except Exception as e:
                print(e)
            self.rosBagProc.terminate()

    def rosbag_default(self):
        self.autowareRosBagTopics.set(DEFAULT_ROS_TOPICS)
        self.autowareRosBagTopicsInclude.set(True)
        self.rosBagTopicLB.delete(0, END)
        for topic in DEFAULT_ROS_TOPICS.split(','):
            self.rosBagTopicLB.insert(END, topic)

    def rosbag_topic_lb_add(self):
        if self.rosBagTopicAddEntryVar.get() != '':
            self.rosBagTopicLB.insert(END, self.rosBagTopicAddEntryVar.get())
            self.rosBagTopicAddEntryVar.set('')
            self.rosBagTopicAddEntry.delete(0, END)

    def create_rosbag_window(self):
        def on_closing():
            # bind closing function here
            self.rosBagWindow.destroy()
            self.rosBagWindow = None

        self.rosBagWindow = Toplevel()
        self.rosBagWindow.title('Ros Bag')
        self.rosBagWindow.focus_set()
        # Handle click X button inline
        self.rosBagWindow.protocol(
            "WM_DELETE_WINDOW",
            lambda: on_closing()
        )

        self.rosBagStartButton = Button(self.rosBagWindow, text="Start Recording", command=self.rosbag_start)
        self.rosBagStopButton  = Button(self.rosBagWindow, text="Stop Recording" , command=self.rosbag_stop)
        if not self.running or self.rosBagRunning:
            self.rosBagStartButton.configure(state=DISABLED)
        
        if not self.rosBagRunning:
            self.rosBagStopButton.configure(state=DISABLED)

        # Add rosbag name input
        self.rosBagNameLabel = Label(self.rosBagWindow, text="Rosbag Name:")
        self.rosBagNameVar = StringVar()
        self.rosBagNameEntry = Entry(self.rosBagWindow, textvariable=self.rosBagNameVar, width=30)
        self.rosBagNameHintLabel = Label(self.rosBagWindow, text="(if not set, saved as timestamp-based name rosbag2_YYYYMMDD_HHMMSS)", fg='gray')

        self.includeTopicsButton = Radiobutton(self.rosBagWindow, variable=self.autowareRosBagTopicsInclude, text=TopicSetting.INCLUDE.value, value=True)
        self.excludeTopicsButton = Radiobutton(self.rosBagWindow, variable=self.autowareRosBagTopicsInclude, text=TopicSetting.EXCLUDE.value, value=False)

        self.topicsLabel = Label(self.rosBagWindow, text = "Topics", font=self.labelFont)

        # calculate the longest topic in list for width with some minimum
        maxLen = 0
        for topic in self.autowareRosBagTopics.get().split(','):
            if len(topic) > maxLen:
                maxLen = len(topic)
        if maxLen == 0:
            maxLen = 25

        self.rosBagTopicLB = Listbox(self.rosBagWindow, width=maxLen)
        for topic in self.autowareRosBagTopics.get().split(','):
            self.rosBagTopicLB.insert(END, topic)
        
        self.rosBagTopicAddEntryVar = StringVar()
        self.rosBagTopicAddEntry    = Entry(self.rosBagWindow, width=maxLen, textvariable=self.rosBagTopicAddEntryVar)

        self.rosBagTopicAddButton   = Button(self.rosBagWindow, text="Add", command=self.rosbag_topic_lb_add)

        lbDelete = lambda: self.rosBagTopicLB.delete(ANCHOR)
        self.rosBagTopicDeleteButton = Button(self.rosBagWindow, text="Delete", command=lbDelete)

        self.rosBagBottomButtonFrame = Frame(self.rosBagWindow)
        self.rosBagTopicSaveButton  = Button(self.rosBagBottomButtonFrame, text="Save", command=self.rosbag_save)
        self.rosBagTopicDefltButton = Button(self.rosBagBottomButtonFrame, text="Default", command=self.rosbag_default)

        self.rosBagStartButton      .grid(row=0, column=0)
        self.rosBagStopButton       .grid(row=0, column=1, sticky='w', padx= 15)
        self.rosBagNameLabel        .grid(row=1, column=0, sticky='e', pady=10)
        self.rosBagNameEntry        .grid(row=1, column=1, sticky='w', padx=5)
        self.rosBagNameHintLabel    .grid(row=2, column=1, sticky='w', padx=5)
        self.topicsLabel            .grid(row=3,column=0, sticky='w')
        self.includeTopicsButton    .grid(row=4,column=0, sticky='w')
        self.excludeTopicsButton    .grid(row=4,column=1, sticky='w')
        self.rosBagTopicLB          .grid(row=5,column=1,pady=10,padx=5)
        self.rosBagTopicAddButton   .grid(row=6, column=0, sticky='e')
        self.rosBagTopicAddEntry    .grid(row=6, column=1, sticky='w',padx=5)
        self.rosBagTopicDeleteButton.grid(row=7,column=0, sticky='e')

        self.rosBagBottomButtonFrame.grid(row=8, column=1, sticky='e')
        self.rosBagTopicDefltButton .grid(row=0, column=0, sticky='e', padx=15)
        self.rosBagTopicSaveButton  .grid(row=0, column=1, sticky='e')


    def create_configWindow(self):
        def on_closing():
            # bind closing function here
            self.configWindow.destroy()
            self.configWindow= None
            
        self.configWindow = Toplevel()
        self.configWindow.title('Configuration')
        self.configWindow.focus_set()
        # Handle click X button inline
        self.configWindow.protocol(
            "WM_DELETE_WINDOW",
            lambda: on_closing()
        )

        self.otherLabel = Label(self.configWindow, text = "Autoware Settings", font=self.labelFont)
        self.autoAPIServButton       = Checkbutton(self.configWindow, text='Automatically Start API Servers',variable=self.autoAPIServ, onvalue=True, offvalue=False)
        self.autowareLogToFileButton = Checkbutton(self.configWindow, text='Log Autoware to file',variable=self.autowareLogToFile, onvalue=True, offvalue=False)
        self.disableLSButton         = Checkbutton(self.configWindow, text='Light Display',variable=self.disableLS, onvalue=False, offvalue=True)
        self.stealth_car_btn         = Checkbutton(self.configWindow, text='Add Sensor Hidden Car',variable=self.stealth_car, onvalue=True, offvalue=False)
        self.otherLabel.grid             (row=4, column=0, pady=10, sticky="SW")
        self.autowareLogToFileButton.grid(row=5, column=0, sticky="W")
        self.autoAPIServButton      .grid(row=6, column=0, sticky="W")
        self.autoImgLabel = Label(self.configWindow, text="Autoware Image:")
        self.autoImgBox = Entry(self.configWindow, textvariable=self.autowareImageVar)
        self.autoImgLabel.grid(row=7, column=0, sticky="W")
        self.autoImgBox  .grid(row=7, column=1, sticky="W")

        
        self.carlaLabel = Label(self.configWindow, text = "CARLA Settings", font=self.labelFont)
        self.carlaServerLabel = Label(self.configWindow, text="Selected CARLA server:")
        self.carlaLabel      .grid(row= 8, column=0, sticky="W")
        self.carlaServerLabel.grid(row= 9, column=0, sticky="W")
        
        self.carlaServerLocLabel = Label(self.configWindow, text="Not set")
        self.carlaServerLocLabel.grid(row=10, column=0, columnspan=30, sticky="W")
        if self.carlaServerLoc.get() != "":
            self.carlaServerLocLabel.configure(text=self.carlaServerLoc.get())
        
        self.selectCarlaServerButton = Button(self.configWindow, text="Select Server EXE", command=self.select_carla_filename)
        self.selectCarlaServerButton.grid(row=11, column=0, sticky="W")

        self.townLabel = Label     (self.configWindow, text="Map (changes on restart)")
        maps = self.get_towns()
        if maps == None:
            maps = TOWN_STRS
        self.townBox   = OptionMenu(self.configWindow, self.townVar, *maps)
        self.townChangeButton = Button(self.configWindow, text="Apply Map", command=self.change_town)
        self.townLabel       .grid(row=12, column=0, sticky="W")
        self.townBox         .grid(row=12, column=1)
        self.townChangeButton.grid(row=12, column=2)

        self.npcLabel = Label(self.configWindow, text="Traffic:", font=self.labelFont)
        vcmd = (self.root.register(self.validateInt), '%P' , '%W')
        self.npcNLabel = Label(self.configWindow, text="Vehicles (0-10):")
        self.npcWLabel = Label(self.configWindow, text="Pedestrians (0-50):")
        self.NEntry    = Entry(self.configWindow, textvariable=self.NVar, validate = 'all', validatecommand = vcmd, width=3)
        self.WEntry    = Entry(self.configWindow, textvariable=self.WVar, validate = 'all', validatecommand = vcmd, width=3)
        self.npcLabel .grid(row=13, column=0, sticky="w")
        self.npcNLabel.grid(row=14, column=0)
        self.NEntry   .grid(row=15, column=1, sticky="w")
        self.npcWLabel.grid(row=16, column=0)
        self.WEntry   .grid(row=17, column=1, sticky="w")

        self.manualLabel = Label(self.configWindow, text = "Manual Control Settings:", font=self.labelFont)
        self.manualLabel    .grid(row=18, column=0, sticky="W")
        self.stealth_car_btn.grid(row=19, column=0, sticky="W")
        self.disableLSButton.grid(row=20, column=0, sticky="W")

        self.filterLabel = Label(self.configWindow, text="Vehicle Filter:")
        self.filterBox = Entry(self.configWindow, textvariable=self.filterVar)
        self.filterLabel.grid(row=21, column=0, sticky="W")
        self.filterBox  .grid(row=21, column=1, sticky="W")

        self.noUnderlineLabelFont = font.Font(self.modeLabel, self.modeLabel.cget("font"))
        self.noUnderlineLabelFont.configure(underline=False)
        self.lidarLabel = Label(self.configWindow, text="LiDAR:", font=self.noUnderlineLabelFont)
        vfcmd = (self.root.register(self.validateFloat),
                '%d', '%i', '%P', '%s', '%S', '%v', '%V', '%W')
        self.lidarMinLabel   = Label(self.configWindow, text="Min Angle:")
        self.lidarMaxLabel   = Label(self.configWindow, text="Max Angle:")
        self.lidarRangeLabel = Label(self.configWindow, text="Range (meters):")
        self.lidarMinEntry   = Entry(self.configWindow, textvariable=self.lidarMinVar  , validate = 'key', validatecommand = vfcmd, width=6)
        self.lidarMaxEntry   = Entry(self.configWindow, textvariable=self.lidarMaxVar  , validate = 'key', validatecommand = vfcmd, width=6)
        self.lidarRangeEntry = Entry(self.configWindow, textvariable=self.lidarRangeVar, validate = 'key', validatecommand = vfcmd, width=6)
        self.lidarLabel     .grid(row=22, column=0, sticky="w")
        self.lidarMinLabel  .grid(row=23, column=0)
        self.lidarMinEntry  .grid(row=23, column=1, sticky="w")
        self.lidarMaxLabel  .grid(row=24, column=0)
        self.lidarMaxEntry  .grid(row=24, column=1, sticky="w")
        self.lidarRangeLabel.grid(row=25, column=0)
        self.lidarRangeEntry.grid(row=25, column=1, sticky="w")

        self.radarLabel = Label(self.configWindow, text="Radar:", font=self.noUnderlineLabelFont)
        self.radarHFoVLabel  = Label(self.configWindow, text="H FoV:")
        self.radarVFoVLabel  = Label(self.configWindow, text="V FoV:")
        self.radarRangeLabel = Label(self.configWindow, text="Min Range Alert (meters):")
        self.radarHFoVEntry  = Entry(self.configWindow, textvariable=self.radarHFoVVar    , validate = 'key', validatecommand = vfcmd, width=6)
        self.radarVFoVEntry  = Entry(self.configWindow, textvariable=self.radarVFoVVar    , validate = 'key', validatecommand = vfcmd, width=6)
        self.radarRangeEntry = Entry(self.configWindow, textvariable=self.radarMinAlertVar, validate = 'key', validatecommand = vfcmd, width=6)
        self.radarLabel     .grid(row=26, column=0, sticky="w")
        self.radarHFoVLabel .grid(row=28, column=0)
        self.radarHFoVEntry .grid(row=28, column=1, sticky="w")
        self.radarVFoVLabel .grid(row=29, column=0)
        self.radarVFoVEntry .grid(row=29, column=1, sticky="w")
        self.radarRangeLabel.grid(row=30, column=0)
        self.radarRangeEntry.grid(row=30, column=1, sticky="w")

        self.dfltButton = Button(self.configWindow, text="Default", command=self.default)
        self.dfltButton.grid(row = 100, column=2)

        self.saveButton = Button(self.configWindow, text="Save", command=self.save)
        self.saveButton.grid(row = 100, column=3)

    def validateInt(self, value_if_allowed, widget_name):
        if value_if_allowed:
            try:
                if not str.isdigit(value_if_allowed):
                    return False
                v = int(value_if_allowed)
                if widget_name == ".!toplevel.!entry2": # vehicle box
                    maxV = NPC_VEC_MAX
                elif widget_name == ".!toplevel.!entry3": # pedestrian box
                    maxV = NPC_PED_NAX
                else: # I don't know why end up here but appears to only happen on load so doesn't matter: values still bound in GUI
                    maxV = 999
                if v <= maxV:
                    return True
                else:
                    return False
            except ValueError as e:
                return False
        else:
            return True

    def validateFloat(self, action, index, value_if_allowed,
                       prior_value, text, validation_type, trigger_type, widget_name):
        if value_if_allowed:
            try:
                v = float(value_if_allowed)
                if v >= 0 and v <= 180:
                    return True
                return False
            except ValueError:
                return False
        else:
            return True

    def change_town(self):
        self.stop()
        self.townChangeButton.configure(state=DISABLED)
        if not self.changing_map:
            try:
                threading.Thread(target = self.change_town_thread, daemon=True).start()
                self.changing_map = True
                self.startButton.configure(state=DISABLED)
            except Exception as e:
                print(e)
                self.error_label.configure(text="Failed to connect to CARLA server and change world.")
        
    def change_town_thread(self):
        sucess = False
        try: # try 1 attempt with a long timeout instead of multiple short attempts
            client = carla.Client('127.0.0.1', 2000)
            client.set_timeout(30)
            client.load_world(self.townVar.get())
            sucess = True
        except Exception as e:
            print("Error when changing map:")
            print(e)
        if not sucess:
            self.error_label.configure(text="Failed to connect to CARLA server and change world.")
        
        self.changing_map = False
        self.check_if_can_start()
        # test just sleep
        time.sleep(5)
        if self.townChangeButton:
            self.townChangeButton.configure(state=NORMAL)

    def select_carla_filename(self):
        if os.name == 'nt': # windows
            fileNames = [("CarlaUE4.exe", "CarlaUE4.exe")]
            execName = "CarlaUE4.exe"
        else: # linux
            fileNames = [("CarlaUE4.sh", "CarlaUE4.sh")]
            execName = "CarlaUE4.sh"

        server = filedialog.askopenfilename(filetypes=fileNames)
        if os.path.basename(server) != execName:
            self.carlaServerLoc.set("")
            self.carlaServerLocLabel.configure(text="Invalid executable", fg="#f00")
        else:
            self.carlaServerLoc.set(server)
            self.carlaServerLocLabel.configure(text=server, fg="#000")

    def rosbagLB_to_topic_list(self):
        allTopics = self.rosBagTopicLB.get(0, END)
        numTopics = self.rosBagTopicLB.size()
        if numTopics <= 0:
            return ''
        else:
            output = allTopics[0]
            for topic in allTopics[1:]:
                output += f',{topic}'
            return output

    def rosbag_save(self):
        topicList = self.rosbagLB_to_topic_list()
        self.autowareRosBagTopics.set(topicList)
        self.configDict['autowareRosBagTopics'] = self.autowareRosBagTopics.get()
        self.configDict['autowareRosBagTopicsInclude'] = self.autowareRosBagTopicsInclude.get()
        try:
            with open(os.path.join(sys.path[0],'GUI_Config.json'), 'w') as fp:
                json.dump(self.configDict, fp)
        except Exception as e:
            self.errorLabel = Label(self.configWindow, text = "Error could not save file: " + str(e) , fg='#f00')
            self.errorLabel.grid(row = 10, column=0, columnspan=9)
            return
    
    def save(self):
        self.configDict['disableLS']         = self.disableLS.get()
        self.configDict['autowareLogToFile'] = self.autowareLogToFile.get()
        self.configDict['autoAPIServ']       = self.autoAPIServ.get()
        self.configDict['autowareImageVar']  = self.autowareImageVar.get()
        self.configDict['stealthCar']        = self.stealth_car.get()
        self.configDict['filter']            = self.filterVar.get()
        self.configDict['carlaServer']       = self.carlaServerLoc.get()
        self.configDict['town']              = self.townVar.get()
        self.configDict['npcVec']            = self.NVar.get()
        self.configDict['npcWlk']            = self.WVar.get()
        self.configDict['lidarMin']          = self.lidarMinVar.get()
        self.configDict['lidarMax']          = self.lidarMaxVar.get()
        self.configDict['lidarRange']        = self.lidarRangeVar.get()
        self.configDict['radarHFoV']         = self.radarHFoVVar.get()
        self.configDict['radarVFoV']         = self.radarVFoVVar.get()
        self.configDict['radarRange']        = self.radarMinAlertVar.get()
        try:
            with open(os.path.join(sys.path[0],'GUI_Config.json'), 'w') as fp:
                json.dump(self.configDict, fp)
            self.configWindow.destroy()
            self.configWindow.update()
            self.configWindow = None
        except Exception as e:
            self.errorLabel = Label(self.configWindow, text = "Error could not save file: " + str(e) , fg='#f00')
            self.errorLabel.grid(row = 10, column=0, columnspan=9)
            return
        try:
            if self.configDict['carlaServer'] != "" :
                serverFolder = os.path.dirname(os.path.abspath(self.configDict['carlaServer']))
                configFile = os.path.join(serverFolder, 'CarlaUE4', 'Config', 'DefaultEngine.ini')
                with open(configFile, 'r') as file :
                    filedata = file.read()

                filedata = re.sub("Town.+", self.configDict['town'], filedata, flags = re.M)

                with open(configFile, 'w') as file:
                    file.write(filedata)
                
        except Exception as e:
            self.errorLabel = Label(self.configWindow, text = "Error could not find CARLA server config file from exe location: " + str(e) , fg='#f00')
            self.errorLabel.grid(row = 10, column=0, columnspan=9)


    def default(self):
        self.disableLS.set(True)
        self.autoAPIServ.set(True)
        self.filterVar.set("vehicle.*")
        self.autowareImageVar.set("autoware")

    def start(self):
        self.startButton.configure(state=DISABLED)
        self.running = True
        self.log_text.delete('1.0', END)
        runCmd = [sys.executable, os.path.join(sys.path[0],"main.py"), "--mode",  str(self.mode)]
        if self.disableLS.get():
            runCmd += ["--disable_light_state_display"]
        if self.stealth_car.get():
            runCmd += ["--attack_add_stealth_car"]
        runCmd += ["--lidar_min"  , self.lidarMinVar.get()]
        runCmd += ["--lidar_max"  , self.lidarMaxVar.get()]
        runCmd += ["--lidar_range", self.lidarRangeVar.get()]
        runCmd += ["--radar_hfov" , self.radarHFoVVar.get()]
        runCmd += ["--radar_vfov" , self.radarVFoVVar.get()]
        runCmd += ["--radar_range", self.radarMinAlertVar.get()]
        runCmd += ["--filter"     , self.filterVar.get()]
        runCmd += ["--number_of_vehicles", self.NVar.get()]
        runCmd += ["--number_of_walkers" , self.WVar.get()]
        if self.enable_autoware:
            runCmd += ["--enable_autoware"]
        threading.Thread(target = self.run_thread, args = [runCmd], daemon=True).start()

    def start_autoware(self):
        print("Starting Autoware",)
        # Ensure mount directories exist to avoid permission issues
        for dir_name in ['rosbags', 'logs', 'videos', 'xai_videos']:
            dir_path = os.path.expanduser(f"~/{dir_name}")
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
                print(f"Created directory: {dir_path}")
        if self.autowareLogToFile.get():
            timestr = time.strftime("%Y%m%d_%H%M%S")
            #with open('autoware.log'+timestr,'w') as f:
            self.autowareShell = subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'Autoware', '-hold', '-l', '-lf', 'autoware.log'+timestr, LINUX_NEW_TERMINAL_ARG, DOCKER_RUN_CMD.format(autowareImage=self.autowareImageVar.get())])
        else:
            self.autowareShell = subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'Autoware',  LINUX_NEW_TERMINAL_ARG, DOCKER_RUN_CMD.format(autowareImage=self.autowareImageVar.get())])
        if self.autoAPIServ.get():
            print("starting PEPPAR Servers")
            if self.autowareLogToFile.get():
                timestr = time.strftime("%Y%m%d_%H%M%S")
                #with open('api_servers.log'+timestr,'w') as f:
                self.apiServShell = subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'API Servers', '-hold', '-l', '-lf', 'api_servers.log'+timestr, LINUX_NEW_TERMINAL_ARG, DOCKER_API_SERV_CMD.format(autowareImage=self.autowareImageVar.get())])
            else:
                self.apiServShell = subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'API Servers', LINUX_NEW_TERMINAL_ARG, DOCKER_API_SERV_CMD.format(autowareImage=self.autowareImageVar.get())])

    def resetCarlaSettingsThread(self):
        try: # try 1 attempt with a long timeout
            client = carla.Client('127.0.0.1', 2000)
            client.set_timeout(30)
            world = client.get_world()
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = 0
            world.apply_settings(settings)
        except Exception as e:
            print(e)
            print("Failed to put CARLA back into asynchronous mode.")

    def stop_autoware(self):
        self.autowareShell.terminate()
        try:
            out = subprocess.check_output(DOCKER_STOP_CMD.format(autowareImage=self.autowareImageVar.get()), stderr=subprocess.STDOUT, shell=True)
        except Exception as e:
            print("Failed to shut down Autoware docker contianer")
            print(e)
        if self.apiServShell:
            self.apiServShell.terminate()
        threading.Thread(target = self.resetCarlaSettingsThread, daemon=True).start()

    def send_kill(self):
        self.stop_sock.sendto(bytes("kill", 'ascii'), ("127.0.0.1", 3000))
        self.stop_sock.sendto(bytes("kill", 'ascii'), ("127.0.0.1", 3002))
        self.stop_sock.sendto(bytes("kill", 'ascii'), ("127.0.0.1", 3003))
        self.stop_sock.sendto(bytes("kill", 'ascii'), ("127.0.0.1", 3004))

    def stop(self):
        try:
            # pulling default from others if change 3003 default param need to change it here
            self.send_kill()
            #TODO os.kill complains about permissions, can't get groupid + CARLAUE4 launches CARLAUE4-Win64-..... only have PID for first
            time.sleep(1) # TODO bit of hack not actually checking process exited just delaying 
            # NOTE button stuff needs to come last: running this function on quit so want above to happen but below may error on quit so just chu
            self.running = False
            self.startButton.configure(state=NORMAL)
            self.stopButton.configure(state=DISABLED)
            self.error_label.configure(text="")
            if self.autowareShell:
                self.stop_autoware()
            if self.apiServShell:
                self.apiServShell.terminate()
            if self.spawnNPCproc:
                self.spawnNPCproc.terminate()
            self.rosbag_stop()
        except Exception as e:
            print("Stop Abnormally", e)

    def start_analysis(self):
        """Kill autoware, carla, rosbag and other processes, then open the analysis window."""
        # Stop all running processes
        self.stop()

        # Kill CARLA process if running
        if self.carlaProc:
            try:
                self.carlaProc.terminate()
                subprocess.run('pkill CarlaUE4*', shell=True, stderr=subprocess.DEVNULL)
            except Exception as e:
                print("Error killing CARLA:", e)

        # Kill any remaining docker containers
        try:
            subprocess.run(DOCKER_STOP_CMD.format(autowareImage=self.autowareImageVar.get()),
                           shell=True, stderr=subprocess.DEVNULL)
        except Exception as e:
            print("Error stopping docker containers:", e)

        # Close other windows if they exist
        if self.configWindow:
            self.configWindow.destroy()
            self.configWindow = None
        if self.rosBagWindow:
            self.rosBagWindow.destroy()
            self.rosBagWindow = None

        # Hide the main control window
        self.root.withdraw()

        # Open the analysis window
        self.create_analysis_window()

    def create_analysis_window(self):
        """Create the Analysis Window with XAI Analysis and LLM Backtrace buttons."""
        def on_closing():
            # Kill XAI analysis Docker container if running
            if self.xaiAnalysisProc:
                try:
                    self.xaiAnalysisProc.terminate()
                    # Also kill the Docker container
                    subprocess.run(DOCKER_STOP_CMD.format(autowareImage=self.autowareImageVar.get()),
                                   shell=True, stderr=subprocess.DEVNULL)
                except Exception as e:
                    print("Error stopping XAI analysis:", e)
                self.xaiAnalysisProc = None
            self.analysisWindow.destroy()
            self.analysisWindow = None
            # Quit the entire program
            self.root.destroy()

        # If window already exists, bring it to focus
        if self.analysisWindow:
            self.analysisWindow.focus_set()
            return

        self.analysisWindow = Toplevel()
        self.analysisWindow.title('Analysis Window')
        self.analysisWindow.focus_set()
        self.analysisWindow.protocol(
            "WM_DELETE_WINDOW",
            lambda: on_closing()
        )

        row = 0

        # ===== XAI Analysis Section =====
        self.xaiLabel = Label(self.analysisWindow, text="XAI Analysis", font=self.labelFont)
        self.xaiLabel.grid(row=row, column=0, columnspan=2, padx=20, pady=(15, 5), sticky='w')
        row += 1

        self.xaiAnalysisButton = Button(self.analysisWindow, text="Run XAI Analysis",
                                         command=self.run_xai_analysis, width=25)
        self.xaiAnalysisButton.grid(row=row, column=0, columnspan=2, padx=30, pady=5, sticky='w')
        row += 1

        # Separator
        self.sep1 = Frame(self.analysisWindow, height=2, bd=1, relief='sunken')
        self.sep1.grid(row=row, column=0, columnspan=2, sticky='ew', padx=15, pady=10)
        row += 1

        # ===== Backtrace Section =====
        self.backtraceLabel = Label(self.analysisWindow, text="Backtrace (RCA)", font=self.labelFont)
        self.backtraceLabel.grid(row=row, column=0, columnspan=2, padx=20, pady=(10, 5), sticky='w')
        row += 1

        self.bagLabel = Label(self.analysisWindow, text="Rosbag:")
        self.bagLabel.grid(row=row, column=0, padx=(30, 5), pady=5, sticky='e')
        self.bagVar = StringVar()
        rosbags = self.get_available_rosbags()
        if rosbags:
            self.bagVar.set(rosbags[0])
        self.bagMenu = OptionMenu(self.analysisWindow, self.bagVar, *rosbags if rosbags else ["(no rosbags found)"])
        self.bagMenu.config(width=28)
        self.bagMenu.grid(row=row, column=1, padx=10, pady=5, sticky='w')
        row += 1

        self.backtraceButton = Button(self.analysisWindow, text="Run Backtrace",
                                       command=self.run_backtrace, width=25)
        self.backtraceButton.grid(row=row, column=0, columnspan=2, padx=30, pady=5, sticky='w')
        row += 1

        # Separator
        self.sep2 = Frame(self.analysisWindow, height=2, bd=1, relief='sunken')
        self.sep2.grid(row=row, column=0, columnspan=2, sticky='ew', padx=15, pady=10)
        row += 1

        # ===== LLM Analysis Section =====
        self.llmLabel = Label(self.analysisWindow, text="LLM Analysis", font=self.labelFont)
        self.llmLabel.grid(row=row, column=0, columnspan=2, padx=20, pady=(10, 5), sticky='w')
        row += 1

        self.rcaLabel = Label(self.analysisWindow, text="RCA Log:")
        self.rcaLabel.grid(row=row, column=0, padx=(30, 5), pady=5, sticky='e')
        self.rcaVar = StringVar()
        rca_logs = self.get_available_rca_logs()
        if rca_logs:
            self.rcaVar.set(rca_logs[0])
        self.rcaMenu = OptionMenu(self.analysisWindow, self.rcaVar, *rca_logs if rca_logs else ["(no rca.log found)"])
        self.rcaMenu.config(width=28)
        self.rcaMenu.grid(row=row, column=1, padx=10, pady=5, sticky='w')
        # Bind refresh to menu click
        self.rcaMenu["menu"].config(postcommand=self.refresh_rca_menu)
        row += 1

        self.llmAnalysisButton = Button(self.analysisWindow, text="Run LLM Analysis",
                                         command=self.run_llm_analysis, width=25)
        self.llmAnalysisButton.grid(row=row, column=0, columnspan=2, padx=30, pady=(5, 15), sticky='w')

    def get_available_rosbags(self):
        """Get list of available rosbag directories from ~/rosbags."""
        rosbags_dir = os.path.expanduser("~/rosbags")
        if not os.path.exists(rosbags_dir):
            return []
        bags = [d for d in os.listdir(rosbags_dir) if os.path.isdir(os.path.join(rosbags_dir, d))]
        bags.sort(reverse=True)  # Most recent first
        return bags

    def get_available_rca_logs(self):
        """Get list of available rca.log files from ~/logs."""
        logs_dir = os.path.expanduser("~/logs")
        if not os.path.exists(logs_dir):
            return []

        # ignore llm.log files that are already the output of llm analysis
        logs = [f for f in os.listdir(logs_dir) if f.endswith('.log') and 'rca' in f.lower() and not f.endswith('llm.log')]
        
        logs.sort(reverse=True)  # Most recent first
        if not logs and os.path.exists(os.path.join(logs_dir, 'rca.log')):
            logs = ['rca.log']
        return logs

    def refresh_rca_menu(self):
        """Refresh the RCA log dropdown menu with current available logs."""
        menu = self.rcaMenu["menu"]
        menu.delete(0, "end")
        rca_logs = self.get_available_rca_logs()
        if rca_logs:
            for log in rca_logs:
                menu.add_command(label=log, command=lambda v=log: self.rcaVar.set(v))
            if self.rcaVar.get() not in rca_logs:
                self.rcaVar.set(rca_logs[0])
        else:
            menu.add_command(label="(no rca.log found)", command=lambda: self.rcaVar.set("(no rca.log found)"))
            self.rcaVar.set("(no rca.log found)")

    def run_xai_analysis(self):
        """Handler for XAI Analysis button - creates a new Docker container and runs log_analysis.py."""
        print("Starting XAI Analysis")
        cmd = DOCKER_XAI_ANALYSIS_CMD.format(autowareImage=self.autowareImageVar.get())
        self.xaiAnalysisProc = subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'XAI Analysis', '-hold', LINUX_NEW_TERMINAL_ARG, cmd])

    def run_backtrace(self):
        """Handler for Backtrace button - runs RCA in Docker."""
        bag_name = self.bagVar.get().strip()
        if not bag_name or bag_name == "(no rosbags found)":
            print("Error: Please select a rosbag")
            return
        print(f"Starting Backtrace (RCA) with bag: {bag_name}")
        backtrace_cmd = DOCKER_BACKTRACE_CMD.format(
            autowareImage=self.autowareImageVar.get(),
            bagName=bag_name
        )
        subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'Backtrace', '-hold', LINUX_NEW_TERMINAL_ARG, backtrace_cmd])

    def run_llm_analysis(self):
        """Handler for LLM Analysis button - runs LLM on host using selected rca.log."""
        rca_log = self.rcaVar.get().strip()
        if not rca_log or rca_log == "(no rca.log found)":
            print("Error: Please select an rca.log file")
            return
        print(f"Starting LLM Analysis on host with log: {rca_log}")
        llm_cmd = f"python3 externals/llm-anaylysis/llm_analysis.py --log $HOME/logs/{rca_log}"
        subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'LLM Analysis', '-hold', LINUX_NEW_TERMINAL_ARG, llm_cmd])

    def start_CARLA(self):
        # start CARLA server
        if self.carlaServerLoc.get() != "" and os.path.exists(self.carlaServerLoc.get()):
            print(f"Found path to CARLA {self.carlaServerLoc.get()}; trying to start it")
            try:
                client = carla.Client('127.0.0.1', 2000)
                client.set_timeout(2.0)
                world = client.get_world()
                success = True
            except RuntimeError as e:
                success = False
            if not success:
                self.log_text.insert(INSERT, "Starting CARLA server \n")
                if os.name == 'nt':
                    subprocess.Popen(self.carlaServerLoc.get())
                else: # TODO think just in background and not own terminal is fine?
                    #subprocess.Popen(["su","-","carla","-", f"{self.carlaServerLoc.get()}"] )
                    self.carlaProc = subprocess.Popen(self.carlaServerLoc.get())
                    #print("would try to start carla but not in WSL")
                    #return
                retry = 0
                while not success and retry < 15: #30s timeout
                    try:
                        client = carla.Client('127.0.0.1', 2000)
                        client.set_timeout(2.0)
                        world = client.get_world()
                        success = True
                    except RuntimeError as e:
                        print("Couldn't connect to CARLA server attempt:", str(retry + 1))
                        print(e)
                    retry += 1
                if not success:
                    self.error_label.configure(text="Failed to automatically start and connect to CARLA "+CARLA_VERSION+" server.")
                    self.running = False
                    self.startButton.configure(state=NORMAL)
                    return
                self.log_text.insert(INSERT, "Done; confirmed can connect to server\n")
            else:
                self.log_text.insert(INSERT, "Found a running server can connect to\n")

    def run_thread(self, runCmd):
        if self.enable_autoware:
            self.start_autoware()
            #TODO hack wait a bit for autoware.local to be setup
            #time.sleep(10)
        # run main.py
        try:
            self.log_text.insert(INSERT, " ".join(runCmd) +"\n")
            out = subprocess.check_output(runCmd, stderr=subprocess.STDOUT)
            self.error_label.configure(text="Need to stop before starting again.")
            self.stopButton.configure(state=NORMAL)
            # TODO why isn't this working in main
            # for WSL testing "--host", "172.25.240.1",
            if int(self.NVar.get()) > 0 or int(self.WVar.get()) > 0:
                cmd = [sys.executable, os.path.join(sys.path[0],"spawn_npc.py"), "-n", self.NVar.get(), "-w", self.WVar.get()]
                self.spawnNPCproc = subprocess.Popen([LINUX_NEW_TERMINAL_CMD, '-T', 'Spawn NPC', LINUX_NEW_TERMINAL_ARG] + cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)

        except subprocess.CalledProcessError as exc:
            errText= "Run failed:"
            if exc.returncode == ErrorCode.COM.value:
                errText += " could not open COM port."
            if exc.returncode == ErrorCode.CARLA.value:
                errText += " could not connect to CARLA."
            if exc.returncode == ErrorCode.FILTER.value:
                errText += " vehicle filter too restrictive."
            if exc.returncode == ErrorCode.AUTOWARE.value:
                errText += " could not find autoware.local dns, please start autoware wsl first"
            self.error_label.configure(text=errText)
            self.running = False
            self.startButton.configure(state=NORMAL)
            out = "FAILED with code " + str(exc.returncode) + "\n" + str(exc.output)
        self.log_text.insert(INSERT, out)

    def set_COM_port(self, *args):
        if self.running:
            return

        self.check_if_can_start()

    def set_mode(self, mode):
        #TODO quick hack to get autoware will not work with more modes but problem for future me
        if mode == MODE_STRS[0]:
            self.enable_autoware = False
            self.mode = 0
        else:
            self.enable_autoware = True
            self.mode = 0
        self.check_if_can_start()

    def check_if_can_start(self):
        self.error_label.configure(text="")
        self.startButton.configure(state=NORMAL)
        if  self.startButton['state'] == 'normal' and (self.running or self.changing_map):
            self.startButton.configure(state=DISABLED)
            self.stopButton.configure(state=NORMAL)
            self.error_label.configure(text="Need to stop before starting again.")

try:
    # allow docker run not as root to be able to connect to xhost (be able to open RViz window)
    subprocess.check_call(['xhost', '+local:docker'], stdout=subprocess.DEVNULL)
except Exception as e:
    print("Could not change xhost settings", e)
root = Tk()
root.title("CARLA control")
root.resizable(False, False)
gui = GUI(root)
gui.start_CARLA()
root.mainloop()
try: # kill manual_control if it is running; don't care about exceptions here as exitting anyways
    gui.send_kill()
    time.sleep(1) # TODO bit of hack not actually checking process exited just delaying 
    if gui.carlaProc != None:
        print("Stopping. Trying to stop CARLA (note errors here are normal):")
        gui.carlaProc.terminate() # this doesn't actually stop the server
        subprocess.run('pkill CarlaUE4*', shell=True) #TODO trying stdout=DEVNULL or PIPE etc. suppresses output but makes it so taskkill doesn't work
except:
    pass