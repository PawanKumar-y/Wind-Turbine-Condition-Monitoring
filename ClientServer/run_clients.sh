#!/bin/bash

conda activate windenv
cd ~/FL-Wind-NBM/ClientServer

tmux new-session -d -s fl_inter

# Penmanshiel
tmux new-window -t fl_inter -n "P_WT04"
tmux send-keys -t fl_inter:P_WT04 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=0 python FLInterClient.py --farm Penmanshiel --turbine WT_04 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

tmux new-window -t fl_inter -n "P_WT05"
tmux send-keys -t fl_inter:P_WT05 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=1 python FLInterClient.py --farm Penmanshiel --turbine WT_05 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

tmux new-window -t fl_inter -n "P_WT06"
tmux send-keys -t fl_inter:P_WT06 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=3 python FLInterClient.py --farm Penmanshiel --turbine WT_06 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

# Kelmarsh
tmux new-window -t fl_inter -n "K_WT04"
tmux send-keys -t fl_inter:K_WT04 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=0 python FLInterClient.py --farm Kelmarsh --turbine WT_04 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

tmux new-window -t fl_inter -n "K_WT05"
tmux send-keys -t fl_inter:K_WT05 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=1 python FLInterClient.py --farm Kelmarsh --turbine WT_05 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

tmux new-window -t fl_inter -n "K_WT06"
tmux send-keys -t fl_inter:K_WT06 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=3 python FLInterClient.py --farm Kelmarsh --turbine WT_06 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

# HillOfTowie
tmux new-window -t fl_inter -n "H_WT04"
tmux send-keys -t fl_inter:H_WT04 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=5 python FLInterClient.py --farm HillOfTowie --turbine WT_04 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

tmux new-window -t fl_inter -n "H_WT05"
tmux send-keys -t fl_inter:H_WT05 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=5 python FLInterClient.py --farm HillOfTowie --turbine WT_05 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

tmux new-window -t fl_inter -n "H_WT06"
tmux send-keys -t fl_inter:H_WT06 "conda activate windenv && cd ~/FL-Wind-NBM/ClientServer && CUDA_VISIBLE_DEVICES=7 python FLInterClient.py --farm HillOfTowie --turbine WT_06 --device cuda:0 --server_host 127.0.0.1 --server_port 9999" Enter

tmux attach -t fl_inter
echo "All 9 clients launched in tmux windows!"