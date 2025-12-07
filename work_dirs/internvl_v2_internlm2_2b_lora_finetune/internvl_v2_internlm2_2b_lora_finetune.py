accumulative_counts = 2
batch_size = 1
betas = (
    0.9,
    0.999,
)
custom_hooks = [
    dict(
        tokenizer=dict(
            pretrained_model_name_or_path='./model/InternVL2-2B',
            trust_remote_code=True,
            type='transformers.AutoTokenizer.from_pretrained'),
        type='xtuner.engine.hooks.DatasetInfoHook'),
]
data_path = './data/MeiShiTianXia/instruction_dataset.json'
data_root = './data/MeiShiTianXia/'
dataloader_num_workers = 4
deepspeed = 'deepspeed_zero3'
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=1000,
        max_keep_ckpts=3,
        save_optimizer=False,
        type='mmengine.hooks.CheckpointHook'),
    logger=dict(
        interval=10,
        log_metric_by_epoch=False,
        type='mmengine.hooks.LoggerHook'),
    param_scheduler=dict(type='mmengine.hooks.ParamSchedulerHook'),
    sampler_seed=dict(type='mmengine.hooks.DistSamplerSeedHook'),
    timer=dict(type='mmengine.hooks.IterTimerHook'))
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
image_folder = './data/MeiShiTianXia/'
launcher = 'none'
llava_dataset = dict(
    data_paths='./data/MeiShiTianXia/instruction_dataset.json',
    image_folders='./data/MeiShiTianXia/',
    max_length=8192,
    model_path='./model/InternVL2-2B',
    template='xtuner.utils.PROMPT_TEMPLATE.internlm2_chat',
    type='xtuner.dataset.InternVL_V1_5_Dataset')
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)
lr = 1e-06
max_epochs = 5
max_length = 8192
max_norm = 1
model = dict(
    freeze_llm=True,
    freeze_visual_encoder=True,
    llm_lora=dict(
        lora_alpha=256,
        lora_dropout=0.05,
        r=128,
        target_modules=None,
        task_type='CAUSAL_LM',
        type='peft.LoraConfig'),
    model_path='./model/InternVL2-2B',
    type='xtuner.model.InternVL_V1_5')
optim_type = 'torch.optim.AdamW'
optim_wrapper = dict(
    accumulative_counts=2,
    clip_grad=dict(error_if_nonfinite=False, max_norm=1),
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ),
        lr=1e-06,
        type='torch.optim.AdamW',
        weight_decay=0.05),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=True,
        convert_to_iter_based=True,
        end=0.15,
        start_factor=1e-05,
        type='mmengine.optim.LinearLR'),
    dict(
        begin=0.15,
        by_epoch=True,
        convert_to_iter_based=True,
        end=5,
        eta_min=0.0,
        type='mmengine.optim.CosineAnnealingLR'),
]
path = './model/InternVL2-2B'
prompt_template = 'xtuner.utils.PROMPT_TEMPLATE.internlm2_chat'
randomness = dict(deterministic=False, seed=None)
resume = False
save_steps = 1000
save_total_limit = 3
tokenizer = dict(
    pretrained_model_name_or_path='./model/InternVL2-2B',
    trust_remote_code=True,
    type='transformers.AutoTokenizer.from_pretrained')
train_cfg = dict(max_epochs=5, type='xtuner.engine.runner.TrainLoop')
train_dataloader = dict(
    batch_size=1,
    collate_fn=dict(type='xtuner.dataset.collate_fns.default_collate_fn'),
    dataset=dict(
        data_paths='./data/MeiShiTianXia/instruction_dataset.json',
        image_folders='./data/MeiShiTianXia/',
        max_length=8192,
        model_path='./model/InternVL2-2B',
        template='xtuner.utils.PROMPT_TEMPLATE.internlm2_chat',
        type='xtuner.dataset.InternVL_V1_5_Dataset'),
    num_workers=4,
    sampler=dict(
        length_property='modality_length',
        per_device_batch_size=2,
        type='xtuner.dataset.samplers.LengthGroupedSampler'))
visualizer = None
warmup_ratio = 0.03
weight_decay = 0.05
work_dir = './work_dirs/internvl_v2_internlm2_2b_lora_finetune'
