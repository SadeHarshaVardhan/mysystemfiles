#!/bin/bash
# Run on the Pi desktop (not SSH):  bash setup_crowpanel_pi.sh
sudo apt install -y grim scrot xdotool ydotool
cd /home/pi/aura && source venv/bin/activate
pip install opencv-python-headless numpy
sudo ydotoold &
sleep 1
echo "Pi IP: $(hostname -I)"
python app.py
