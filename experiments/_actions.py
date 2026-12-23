"""Body cues shared by the control and retrieval experiments."""

ACTION_SPECS = [
    {
        "key": "no_leg",
        "instruction": "腿不动，只摆动手臂",
        "match_keywords": ("臂", "手"),
        "avoid_keywords": ("腿", "脚", "膝", "迈", "跳", "踏"),
    },
    {
        "key": "leg_lift",
        "instruction": "屈膝抬腿",
        "match_keywords": ("腿", "膝", "脚"),
        "avoid_keywords": (),
    },
    {
        "key": "arm_open",
        "instruction": "双臂向外展开",
        "match_keywords": ("摆开", "展开", "伸展", "展臂", "臂"),
        "avoid_keywords": (),
    },
    {
        "key": "torso_turn",
        "instruction": "躯干向一侧转动",
        "match_keywords": ("转", "扭", "躯干", "腰"),
        "avoid_keywords": (),
    },
]
