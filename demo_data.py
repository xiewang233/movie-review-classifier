"""生成小量示例数据用于跑通训练流程。每类约 80 条训练 + 20 条验证 + 20 条测试。

这些数据是手写的简短示例，仅用于验证代码，不代表真实数据集分布。
真实训练请用 prepare_data.py 接入 DMSC 数据集或你自己的 CSV。
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

# 差评 / 中评 / 好评 各一些短评论模板（用于跑通流程）
NEGATIVE_TEMPLATES = [
    "剧情太烂了，全程尿点，浪费时间。",
    "演员演技尴尬，台词也很差，看不下去。",
    "特效像五毛钱，毫无诚意。",
    "看完就后悔买票了，烂片一部。",
    "故事讲得稀碎，逻辑混乱。",
    "声画不同步，字幕错误百出。",
    "导演水平堪忧，整部电影毫无节奏感。",
    "节奏拖沓到爆，最后一小时简直煎熬。",
    "强行煽情，结尾崩坏。",
    "表演僵硬，配音出戏。",
    "宣传大于内容，名不副实。",
    "翻拍毁了原作，没眼看。",
    "滤镜把人脸涂成塑料，丑拒。",
    "剧情老套，套路满天飞，毫无新意。",
    "三流编剧也写不出这么糟糕的本子。",
    "镜头晃得头晕，剪辑稀烂。",
    "全程尴尬症犯了，笑点冷得掉牙。",
    "看完气得想报警，浪费生命。",
    "演员阵容豪华，结果都是来打酱油。",
    "三观有问题，胡编乱造。",
]

NEUTRAL_TEMPLATES = [
    "整体一般，谈不上惊艳也谈不上难看。",
    "特效还可以，剧情平庸，可以一看。",
    "节奏有些慢，但演员演技在线。",
    "中规中矩的爆米花电影，打发时间还行。",
    "开头不错，中段开始注水，结尾平淡。",
    "题材新颖，可惜执行一般。",
    "视听效果还行，故事差强人意。",
    "笑点有几处，整体平平。",
    "看一遍图个乐，二刷没动力。",
    "演员卖力，剧本欠缺火候。",
    "部分桥段有亮点，整体割裂。",
    "没想象中那么差，也没传说中那么好。",
    "摄影配乐可圈可点，叙事节奏偏弱。",
    "勉强及格，回头不会推荐朋友。",
    "改编幅度大，原作粉可能不爽。",
    "动作戏不错，文戏偏弱。",
    "看完没什么印象，谈不上失望。",
    "立意挺好，节奏没把控住。",
    "前半段佳，后半段疲软。",
    "流水线作品，没什么记忆点。",
]

POSITIVE_TEMPLATES = [
    "神作！剧情紧凑，演员演技在线，强烈推荐。",
    "看完久久不能平静，导演功力深厚。",
    "今年看过最好的电影，没有之一。",
    "每一个镜头都美到窒息，配乐神级。",
    "细节满分，二刷依然觉得精彩。",
    "剧本扎实，反转让人拍案叫绝。",
    "演员表演入木三分，被深深打动。",
    "节奏掌控完美，全程无尿点。",
    "故事温暖治愈，看完心里很亮堂。",
    "特效炸裂，IMAX 体验满分。",
    "前半段铺垫耐心，后半段爆发震撼。",
    "配乐和画面完美契合，氛围感拉满。",
    "结尾那段独白直接泪崩。",
    "人物塑造立体，每个配角都有光彩。",
    "导演的诚意肉眼可见，强烈推荐进影院。",
    "看完想立刻推荐给所有人。",
    "国产片的惊喜之作，希望多拍一些。",
    "深刻又不失娱乐性，难得。",
    "节奏舒服，台词有质感，演员状态极佳。",
    "翻拍比原作还打动我，少见。",
]


def _expand(templates: list[str], n: int, rng: random.Random) -> list[str]:
    out: list[str] = []
    while len(out) < n:
        t = rng.choice(templates)
        if rng.random() < 0.3:
            prefix = rng.choice(["这部电影", "影片", "总的来说，", "真的", "个人觉得", ""])
            suffix = rng.choice(["", "。", "～", "..."])
            out.append(prefix + t + suffix)
        else:
            out.append(t)
    return out[:n]


def build_split(rng: random.Random, n_train: int = 80, n_dev: int = 20, n_test: int = 20):
    def make(n):
        items = []
        items.extend((t, 0) for t in _expand(NEGATIVE_TEMPLATES, n, rng))
        items.extend((t, 1) for t in _expand(NEUTRAL_TEMPLATES, n, rng))
        items.extend((t, 2) for t in _expand(POSITIVE_TEMPLATES, n, rng))
        rng.shuffle(items)
        return items
    return make(n_train), make(n_dev), make(n_test)


def write_csv(path: Path, rows: list[tuple[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)
    counts = {0: 0, 1: 0, 2: 0}
    for _, y in rows:
        counts[y] += 1
    print(f"{path.name}: {len(rows)} rows  差评:{counts[0]} 中评:{counts[1]} 好评:{counts[2]}")


def main() -> None:
    rng = random.Random(42)
    out_dir = Path("data")
    train, dev, test = build_split(rng)
    write_csv(out_dir / "train.csv", train)
    write_csv(out_dir / "dev.csv", dev)
    write_csv(out_dir / "test.csv", test)
    print(f"\n示例数据已写入 {out_dir.resolve()}")
    print("注意：这只是跑通流程的玩具数据，真实训练请用 prepare_data.py 接入 DMSC 等数据集。")


if __name__ == "__main__":
    main()
