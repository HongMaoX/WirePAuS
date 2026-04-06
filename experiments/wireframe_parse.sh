cd src
# train
python main.py --task wireframe_parse --exp_id HTFFTDCN3 --dataset cities_hp --arch hourglass --batch_size 14 --master_batch 10 --lr 2.5e-4 --num_epochs 250 --lr_step 200 --resume
# test
python test.py --task wireframe_parse --exp_id HTFFTDCN3 --dataset cities_hp --arch hourglass --load_model exp/wireframe_parse/HTFFTDCN3/model_best.pth