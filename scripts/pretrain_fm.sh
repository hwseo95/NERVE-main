# Stage 2: EEG foundation-model pretraining (requires outputs/pretrain_checkpoints/quantizer/vq_ckpt_best.pth)
python pretrain_eegmodel.py --devices 0,1 --use_ddp --dist_url tcp://127.0.0.1:20001
