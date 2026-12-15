# Stage 1: vector-quantizer (tokenizer) pretraining
python pretrain_nrvq.py --devices 0,1,2,3 --use_ddp --dist_url tcp://127.0.0.1:20000
