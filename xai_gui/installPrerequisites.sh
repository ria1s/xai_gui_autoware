#!/bin/bash

# Enable debug output
# set -x

pkgs_to_install=""
apt_installed_pkgs=$(apt list --installed 2> /dev/null)

function check_package() {
    if ! [[ "$apt_installed_pkgs" =~ "${1}/" ]]; then
        pkgs_to_install+="${1} "
    fi
}

if [ -f /etc/os-release ]; then
    . /etc/os-release
else
    echo -e "$(tput bold)ERROR:\t/etc/os-release not found.$(tput sgr0)\n\tThis is designed to be run on Ubuntu 22.04 or 24.04,\n\tif you are recieving this error please check the consistency of your system"
    exit -1
fi

if [ "$ID" != "ubuntu" ] || ([ "$VERSION_ID" != "22.04" ] && [ "$VERSION_ID" != "24.04" ]); then
    echo -e "$(tput bold)Only Ubuntu 22.04 or 24.04 is supported.$(tput sgr0)\nPlease consult the CARLA PASTA GUI manual for requirements to be installed manually if you would like to proceed."
    exit -1
fi


# check apt packages installed needed by both versions
check_package python3-tk
check_package libomp5
check_package xterm
check_package ffmpeg

# if we are using --net=host for docker launch (which is required on 22.04 but optional on 24.04) need the sysctl outside of the docker
# Check the sysctl value, check for min 20MB on rmem_max
if [ $(( "$(sysctl -n net.core.rmem_max)" < 33554432 )) != 0 ]; then
    echo "sysctl rmem_max is set lower then the required threshold of 20MB"
    echo "PEPPAR Autoware will not operate properly without this setting being allowed."
    echo "Install sysctl.d file to set net.core.rmem_max to 20MB allowed on boot, password will be asked for sudo"
    
    read -p "$(tput bold)Proceed y/n?$(tput sgr0) " -r
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        sudo tee /etc/sysctl.d/99-rmem_max.conf > /dev/null << EOF
net.core.rmem_max=33554432
EOF
        sudo sysctl -w net.core.rmem_max=33554432
    else 
        echo "sysctl net.core.rmem_max is not set at the proper size, the PEPPAR Autoware system may not operate properly"
    fi
fi


if [ "$VERSION_ID" == "24.04" ]; then
    check_package curl
    check_package libtiff6
fi

if [ -n "$pkgs_to_install" ]; then
    echo "The following packages are currently not installed:"
    for package in $pkgs_to_install
    do
        echo -e "\t$package"
    done

    read -p "$(tput bold)Proceed to install y/n?$(tput sgr0) " -r

    if [[ $REPLY =~ ^[Yy]$ ]]; then
        sudo apt install $pkgs_to_install
    else 
        echo "${pkgs_to_install}packages were not installed. PEPPAR Autoware may not operate properly"
    fi
fi


install_pyenv_310_if_does_not_exists()
{
    if compgen -G "$HOME/.pyenv/versions/3.10.*" > /dev/null; then
        :
    else
        pyenv install 3.10
    fi
}

if [ "$VERSION_ID" == "24.04" ]; then
    if [ ! -f //usr/lib/x86_64-linux-gnu/libtiff.so.5 ]; then
        if [ ! -f //usr/lib/x86_64-linux-gnu/libtiff.so.6 ]; then
            echo "libtiff.so.5 and libtiff.so.6 not found 5 is required but can be symlinked from 6"
        else
            read -p "$(tput bold)libtiff.so.5 not found this is cross compatible with so.6 but requires permission to symlink proceed y/n?$(tput sgr0) " -r
            if [[ $REPLY =~ ^[Yy]$ ]]; then
                sudo ln -s /usr/lib/x86_64-linux-gnu/libtiff.so.6 /usr/lib/x86_64-linux-gnu/libtiff.so.5
            else
                echo "Note libtiff5 is required to use CARLA API. If see ImportError: libtiff.so.5: cannot open shared object file: No such file or directory. Please symlink libtiff.so.5 -> libtiff.so.6"
            fi
        fi
    fi

    if  command -v pyenv >/dev/null 2>&1; then
        install_pyenv_310_if_does_not_exists
    else
        echo "On Ubuntu 24.04 Python3.10 is required but not installed by default."
        echo "This script will use pyenv to manage multiple Python versions but this requires more packages to be installed"
        read -p "$(tput bold)Proceed to install pyenv to install specific version y/n?$(tput sgr0) " -r
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            sudo apt update; sudo apt install make build-essential libssl-dev zlib1g-dev \
libbz2-dev libreadline-dev libsqlite3-dev curl git \
libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev
            curl -fsSL https://pyenv.run | bash
            echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
            echo '[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
            echo 'eval "$(pyenv init - bash)"' >> ~/.bashrc
            echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.profile
            echo '[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.profile
            echo 'eval "$(pyenv init - bash)"' >> ~/.profile
            pyenvEnvSetupScript=$(dirname $(readlink -f "$0"))"/setupPyenvFor2404.sh"
            source ~/.bashrc
            install_pyenv_310_if_does_not_exists
        else 
            echo "Pyenv not installed. Note specifically Python version 3.10 is required"
        fi
    fi
fi

if [ "$VERSION_ID" == "24.04" ]; then
    if  command -v pyenv >/dev/null 2>&1; then
        pyenv local 3.10
    fi
fi

requirementsTxt=$(dirname $(readlink -f "$0"))"/requirements.txt"
if python3 -m pip install -r $requirementsTxt; then
    :
else
    echo "Pip was not installed note the Python packages listed in requirements.txt are needed to use PEPPAR GUI"
fi

xaiRequirementsTxt=$(dirname $(readlink -f "$0"))"/externals/xai-analysis/requirements.txt"
if [ -f "$xaiRequirementsTxt" ]; then
    if python3 -m pip install -r $xaiRequirementsTxt; then
        :
    else
        echo "Failed to install xai-analysis requirements. Note the Python packages listed in externals/xai-analysis/requirements.txt are needed for XAI analysis"
    fi
fi

llmRequirementsTxt=$(dirname $(readlink -f "$0"))"/externals/llm-anaylysis/requirements.txt"
if [ -f "$llmRequirementsTxt" ]; then
    if python3 -m pip install -r $llmRequirementsTxt; then
        :
    else
        echo "Failed to install llm-anaylysis requirements. Note the Python packages listed in externals/llm-anaylysis/requirements.txt are needed for LLM analysis"
    fi
fi

# Setup Ollama for LLM analysis (runs on host)
echo "Setting up Ollama for LLM analysis..."
if ! command -v ollama &> /dev/null; then
    echo "Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
fi

# Start Ollama server if not running
if ! pgrep -x ollama > /dev/null; then
    echo "Starting Ollama server..."
    ollama serve > /dev/null 2>&1 &
    sleep 3
fi

# Pull model if needed
echo "Pulling llama3.1:8b model (if needed)..."
ollama pull llama3.1:8b

# Set Multicast on lo if not set
ip link show lo | grep MULTICAST > /dev/null
if [ $? != 0 ]; then
    echo "Setting lo Multicast on..."
    sudo ip link set lo multicast on
fi