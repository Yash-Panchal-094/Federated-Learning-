# FL setup: Main_Model and GPS_Model (Victus laptop = server, 4 Raspberry Pis = clients)

Two separate packages. Keep them in separate folders on the laptop and on the Pis.

| | Main_Model | GPS_Model |
|---|---|---|
| Prediction | 6 sensor and battery classes | 4 GPS classes |
| Data prep script | prepare_data_v4.py | prepare_gps_v4.py |
| Features / classes | 97 / 6 | 59 / 4 |
| Raw data folder (40 csv) | Main_Model | GPS_Model |
| Laptop folder | node_fl_v4 | node_fl_gps |
| Pi folder | ~/node_fl_v3 | ~/node_gps |
| Results folder | results_v4 | results_gps |

## What each file does
| File | Use |
|---|---|
| prepare_data_v4.py / prepare_gps_v4.py | Turns the 40 csv files into 4 node folders (N1 to N4), builds the features, makes the train and test split, zips each node |
| model_common2.py | The neural network (128, 64 hidden layers, dropout 0.2) |
| local_train.py | Training on a Pi (3 epochs, batch 256, Adam) including the FedProx penalty, and testing |
| fedagg.py | The server's merging rules: average, momentum, Adam, Yogi |
| algo_settings.py | The five algorithms (FedAvg, FedProx, FedAvgM, FedAdam, FedYogi) and their settings |
| run_server_v4.py | The FL server on the laptop. Runs all 5 algorithms one after another |
| run_client_v4.py | The FL client, one per Pi. Gets everything from the server |

## Node to Pi
| Node | Place | Pi hostname | Pi user | Zip |
|---|---|---|---|---|
| N1 | haul road | pi-1 | pi_1 | node_N1.zip |
| N2 | deep pit | pi-4 | pi_4 | node_N2.zip |
| N3 | fire zone | pi-3 | pi_3 | node_N3.zip |
| N4 | office workshop | pi-2 | pi_2 | node_N4.zip |

If a Pi name does not resolve, use its IP address from `hostname -I` on that Pi.

## Rounds: 10 per algorithm = 50 in total
`--rounds` counts rounds PER algorithm. The server runs 5 algorithms (fedavg, fedprox, fedavgm, fedadam, fedyogi),
so `--rounds 10` gives 10 x 5 = 50 rounds in total. Do not set 50.
The settings used in the experiment: seed 0, fold 5 (train runs 1 to 8, test runs 9 and 10), 4 clients, 700,000 train and 140,000 test rows per Pi.

---
# A. Main_Model

## A1. Laptop: make the data
Open Command Prompt in the Main_Model folder (put the 40 csv files in a sub-folder named Main_Model):
```
py -3.12 prepare_data_v4.py --src .\Main_Model --out .\node_data_v4 --fold 5
```
`dir node_data_v4` must show node_N1 to node_N4 and node_N1.zip to node_N4.zip.

## A2. Laptop: copy files to each Pi
First make the folder, then copy the scripts and that Pi's own node zip. One block per Pi:

Pi 1 (N1):
```
ssh pi_1@pi-1 "mkdir -p ~/node_fl_v3"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_1@pi-1:~/node_fl_v3/
scp node_data_v4\node_N1.zip pi_1@pi-1:~/node_fl_v3/
```
Pi 4 (N2):
```
ssh pi_4@pi-4 "mkdir -p ~/node_fl_v3"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_4@pi-4:~/node_fl_v3/
scp node_data_v4\node_N2.zip pi_4@pi-4:~/node_fl_v3/
```
Pi 3 (N3):
```
ssh pi_3@pi-3 "mkdir -p ~/node_fl_v3"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_3@pi-3:~/node_fl_v3/
scp node_data_v4\node_N3.zip pi_3@pi-3:~/node_fl_v3/
```
Pi 2 (N4):
```
ssh pi_2@pi-2 "mkdir -p ~/node_fl_v3"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_2@pi-2:~/node_fl_v3/
scp node_data_v4\node_N4.zip pi_2@pi-2:~/node_fl_v3/
```

## A3. On each Pi: unpack (once)
Log in to the Pi, then run its own line:
```
cd ~/node_fl_v3
unzip -o node_N1.zip        # Pi 1. Use node_N2.zip on pi-4, node_N3.zip on pi-3, node_N4.zip on pi-2
source ~/fl_env/bin/activate
python -c "import flwr, tensorflow; print(flwr.__version__)"     # prints 1.38.0
```

## A4. Laptop: start the server FIRST
```
py -3.12 run_server_v4.py --algos fedavg,fedprox,fedavgm,fedadam,fedyogi --rounds 10 --min_clients 4 --seed 0 --run_name main_fold5 --out_dir results_v4
```
Wait until it says it is waiting for clients. Find the laptop's IP with `ipconfig` (call it VICTUS_IP).

## A5. Each Pi: start its client (after the server is running)
Pi 1 (N1):
```
cd ~/node_fl_v3 && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N1 > client.log 2>&1 &
```
Pi 4 (N2):
```
cd ~/node_fl_v3 && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N2 > client.log 2>&1 &
```
Pi 3 (N3):
```
cd ~/node_fl_v3 && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N3 > client.log 2>&1 &
```
Pi 2 (N4):
```
cd ~/node_fl_v3 && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N4 > client.log 2>&1 &
```
Watch a Pi: `tail -f client.log`. The run is finished when the server prints that all 5 algorithms are done. Results are in `results_v4\main_fold5`.

---
# B. GPS_Model (same steps, GPS files and folders)

## B1. Laptop: make the data
Open Command Prompt in the GPS_Model folder (put the 40 GPS csv files, the 7-column ones, in a sub-folder named GPS_Model):
```
py -3.12 prepare_gps_v4.py --src .\GPS_Model --out .\gps_node_data --fold 5
```
It prints `59 features per row`. `dir gps_node_data` must show node_N1 to node_N4 and the four zips.

## B2. Laptop: copy files to each Pi
Pi 1 (N1):
```
ssh pi_1@pi-1 "mkdir -p ~/node_gps"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_1@pi-1:~/node_gps/
scp gps_node_data\node_N1.zip pi_1@pi-1:~/node_gps/
```
Pi 4 (N2):
```
ssh pi_4@pi-4 "mkdir -p ~/node_gps"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_4@pi-4:~/node_gps/
scp gps_node_data\node_N2.zip pi_4@pi-4:~/node_gps/
```
Pi 3 (N3):
```
ssh pi_3@pi-3 "mkdir -p ~/node_gps"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_3@pi-3:~/node_gps/
scp gps_node_data\node_N3.zip pi_3@pi-3:~/node_gps/
```
Pi 2 (N4):
```
ssh pi_2@pi-2 "mkdir -p ~/node_gps"
scp run_client_v4.py model_common2.py local_train.py algo_settings.py pi_2@pi-2:~/node_gps/
scp gps_node_data\node_N4.zip pi_2@pi-2:~/node_gps/
```

## B3. On each Pi: unpack (once)
```
cd ~/node_gps
unzip -o node_N1.zip        # Pi 1. Use node_N2.zip on pi-4, node_N3.zip on pi-3, node_N4.zip on pi-2
source ~/fl_env/bin/activate
```

## B4. Laptop: start the server FIRST
```
py -3.12 run_server_v4.py --algos fedavg,fedprox,fedavgm,fedadam,fedyogi --rounds 10 --min_clients 4 --seed 0 --n_features 59 --n_classes 4 --run_name gps_fold5 --out_dir results_gps
```

## B5. Each Pi: start its client (after the server is running)
Pi 1 (N1):
```
cd ~/node_gps && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N1 > client.log 2>&1 &
```
Pi 4 (N2):
```
cd ~/node_gps && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N2 > client.log 2>&1 &
```
Pi 3 (N3):
```
cd ~/node_gps && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N3 > client.log 2>&1 &
```
Pi 2 (N4):
```
cd ~/node_gps && source ~/fl_env/bin/activate
nohup python run_client_v4.py --server_ip VICTUS_IP --data_dir node_N4 > client.log 2>&1 &
```
Results are in `results_gps\gps_fold5`.

---
## Notes
- Start the server first, then the 4 clients. Run only one client per Pi.
- To stop a client on a Pi: `pkill -f "[r]un_client_v4.py"`
- A run name must be new each time. Use `--overwrite` to replace an old one, or pick another `--run_name`.
- N3 and N4 have no "relocation" rows in the GPS test data, so their relocation recall shows as -1. This is normal.
- The raw csv files are not included.
