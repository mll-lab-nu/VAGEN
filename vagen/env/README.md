## Environment Installation

### SVG
```
pip install "bs4"
pip install "svgpathtools"
pip install "cairosvg"
pip install "dreamsim"

# Probably you also need:
sudo apt-get update && sudo apt-get install -y libcairo2
```

### Navigation
```
pip install ai2thor==5.0.0
pip install numpy==1.25.1

# Refer to https://github.com/EmbodiedBench/EmbodiedBench, probably you also need:
sudo apt-get update && sudo apt-get -y install libvulkan1
sudo apt install vulkan-tools
```

Below is outdated information kept for backup purposes:
```
# export CUDA_VISIBLE_DEVICES
# For headless servers, additional setup is required:
# Install required packages
sudo apt-get install -y pciutils
sudo apt-get install -y xorg xserver-xorg-core xserver-xorg-video-dummy
#Start X server in a tmux window
python vagen/env/navigation/startx.py 1
```

### PrimitiveSkill
```
pip install mani_skill==3.0.0b20
python -m mani_skill.utils.download_asset "PickSingleYCB-v1" -y
python -m mani_skill.utils.download_asset partnet_mobility_cabinet -y

# Refer to https://github.com/haosulab/ManiSkill, probably you also need:
sudo apt-get update && sudo apt-get install -y libx11-6
sudo apt-get update && sudo apt-get install -y libgl1-mesa-glx
```

## Benchmark your Env and Service
env/service running time varies on different devices, you can benchmark current env/service or debug your own env/service as follow:
### Start a env benchmark
```
# run env script
./scripts/benchmark/env_benchmark/frozenlake/run.sh
```

### Service test
```
# start a server in a tmux session
python vagen/server/server.py

# run service script
./scripts/benchmark/service_benchmark/frozenlake/run.sh
```

