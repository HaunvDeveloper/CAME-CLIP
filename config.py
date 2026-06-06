import os


class Config:
    # ── Paths ──────────────────────────────────────────────────────────────
    root_dir   = '/kaggle/input/raer-enhanced/RAER/RAER'
    train_list = '/kaggle/working/annotation/train.txt'
    test_list  = '/kaggle/working/annotation/test.txt'
    output_dir = './outputs/motion_text_caer_run_raw'

    # ── Training ───────────────────────────────────────────────────────────
    seed        = 42
    gpu         = 0
    workers     = 4
    epochs      = 20
    batch_size  = 16     # reduce to 8 if OOM

    # ── Learning rates ─────────────────────────────────────────────────────
    lr_head      = 1e-4
    lr_prompt    = 1e-3
    weight_decay = 1e-4

    @classmethod
    def lr_logit(cls) -> float:
        return cls.lr_prompt * 0.01

    # ── Model ──────────────────────────────────────────────────────────────
    num_classes   = 5
    num_segments  = 16
    backbone_name = 'ViT-B/32'
    hidden_dim    = 512

    # ── Prompt ─────────────────────────────────────────────────────────────
    n_ctx     = 16
    ctx_init  = ''

    class_names = ['Neutrality', 'Enjoyment', 'Confusion', 'Fatigue', 'Distraction']

    class_descriptors = [
        'Relaxed mouth,open eyes,neutral eyebrows,no noticeable emotional changes,'
        'engaged with study materials, or natural body posture.',
        'Upturned mouth corners,sparkling eyes,relaxed eyebrows,focused on course content,'
        'or occasionally nodding in agreement.',
        'Furrowed eyebrows, slightly open mouth, wandering or puzzled gaze, '
        'chin rests on the palm,or eyes lock on learning material.',
        'Mouth opens in a yawn, eyelids droop, head tilts forward, '
        'eyes lock on learning material, or hand writing.',
        'Shifting eyes, restless or fidgety posture, relaxed but unfocused expression,'
        'frequently checking phone,or averted gaze from study materials.',
    ]

    # ── Class counts (for loss balancing) ─────────────────────────────────
    # Order matches class_names: Neutrality, Enjoyment, Confusion, Fatigue, Distraction
    class_counts = [1383, 129, 30, 157, 422]

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
