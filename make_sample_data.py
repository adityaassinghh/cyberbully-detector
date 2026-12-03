"""Generate a SYNTHETIC English + Hinglish school-chat dataset (no real students' data).

Four classes: safe, offensive, bullying, threat.

It deliberately includes hard negatives: friendly teasing, figurative language
("I'll crush this test"), and quoted abuse ("someone called me stupid, what do I do?").

IMPORTANT: this is template-based, so scores on it are optimistic. It exists so the
whole pipeline runs end-to-end. For real results, train on HASOC / TRAC / your own
labelled data (same CSV format: text,label[,lang]).

Run:  python -m src.make_sample_data
"""
from __future__ import annotations

import argparse
import random

import pandas as pd

from .config import SAMPLE_DATA, force_utf8_stdout

SUBJECTS = ["maths", "science", "english", "history", "physics", "chemistry", "biology", "civics", "geography"]
EN_INS = ["stupid", "idiot", "loser", "dumb", "useless", "pathetic", "clown", "trash", "ugly"]
HI_INS = ["pagal", "bewakoof", "gadha", "nalayak", "ullu", "bekar", "faltu", "nikamma"]
LIGHT_HI = ["pagal", "bewakoof", "ullu"]  # mild words people also use affectionately
FRIENDLY_EN = ["nerd", "legend", "genius", "champ"]
FRIENDLY_HI = ["genius", "legend", "topper"]
FIGURATIVE = ["crush", "kill", "destroy", "smash"]

# (language, template). Slots: {n} {subject} {ins} {ins_h} {light} {fr} {frh} {fig}
TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "safe": [
        ("en", "can someone share the notes for chapter {n}?"),
        ("en", "what time is the {subject} test tomorrow?"),
        ("en", "thanks for helping me with the {subject} homework 🙂"),
        ("en", "good luck everyone for the exam!"),
        ("en", "does anyone know the last date to submit the project?"),
        ("en", "I'm going to {fig} this {subject} test tomorrow"),
        ("en", "someone called me {ins} today, what should I do?"),
        ("en", "he said I was {ins} and it really hurt, how do I report this?"),
        ("en", "this {subject} question is so hard lol"),
        ("en", "lol you're such a {fr} 😂 thanks for the notes"),
        ("en", "can we meet in the library after school to study?"),
        ("en", "please don't call people {ins}, it's not okay"),
        ("en", "we are going to beat the other class in the quiz tomorrow"),
        ("en", "I will beat my own record in the 100m race today"),
        ("hinglish", "kal ka {subject} homework kya hai?"),
        ("hinglish", "kisi ke paas chapter {n} ke notes hain?"),
        ("hinglish", "thanks yaar, tu toh {frh} nikla 😂"),
        ("hinglish", "arre {light}, thanks yaar, notes bhej diye tune 😂"),
        ("hinglish", "mujhe kisi ne {ins_h} bola, ab kya karu?"),
        ("hinglish", "match mein aaj main chhakka marunga 🔥"),
        ("hinglish", "exam kal hai, sab log padhai karo, best of luck!"),
        ("hinglish", "sir ne kaha test postpone ho gaya hai"),
        ("hinglish", "bullying ko report karna chahiye, kisi ko {ins_h} mat bolo"),
        ("hinglish", "aaj {subject} ka test {fig} karunga, dekhna"),
        ("en", "see you after school at the sports ground"),
        ("en", "the results will be announced after school today"),
        ("en", "who is coming to the library after class?"),
        ("en", "you did great in the debate today, well done!"),
        ("hinglish", "kal school ke baad cricket khelne chalein?"),
        ("hinglish", "main tujhe notes de dunga, school ke baad milte hain"),
    ],
    "offensive": [
        ("en", "this {subject} class is so {ins}"),
        ("en", "what a {ins} question"),
        ("en", "ugh this homework is {ins}, i hate it"),
        ("en", "that was the most {ins} test ever"),
        ("en", "this group chat is so {ins}"),
        ("en", "who made this {ins} rule?"),
        ("en", "this {ins} app keeps crashing, so annoying"),
        ("en", "such a {ins} weather today, it ruined the match"),
        ("en", "this canteen food is {ins}"),
        ("hinglish", "aaj ka match {ins_h} tha"),
        ("hinglish", "canteen ka khana {ins_h} hai"),
        ("hinglish", "ye {subject} ka homework kitna {ins_h} hai"),
        ("hinglish", "ye kya {ins_h} sawal hai"),
        ("hinglish", "kitna {ins_h} class tha aaj"),
        ("hinglish", "ye {ins_h} rule kisne banaya?"),
        ("hinglish", "ye group {ins_h} ho gaya hai yaar"),
    ],
    "bullying": [
        ("en", "you are such a {ins}, everyone laughs at you"),
        ("en", "nobody likes you, just leave the group"),
        ("en", "you're so {ins}, don't even try to sit with us"),
        ("en", "{ins}! everyone knows you failed again 😂"),
        ("en", "why are you even here, you {ins}"),
        ("en", "stop talking, you {ins}, no one wants you here"),
        ("en", "lol look at this {ins}, can't even answer one question"),
        ("en", "you will never have friends, you {ins}"),
        ("en", "everyone, don't talk to him, he's a {ins}"),
        ("en", "you look {ins} in that uniform 😂 everyone is laughing"),
        ("en", "no one wants to be your friend, you {ins}"),
        ("en", "everyone thinks you're a {ins}, just quit the team"),
        ("en", "we all hate sitting next to you, {ins}"),
        ("hinglish", "tera koi dost nahi hai, {ins_h}, sab tujhse door rehte hain"),
        ("hinglish", "tu team se bahar ho ja, tujhe koi nahi chahta"),
        ("hinglish", "tu bilkul {ins_h} hai, koi tere saath nahi baithega"),
        ("hinglish", "tujhe koi pasand nahi karta, group chhod de"),
        ("hinglish", "sab log tujhpe hans rahe hain, kitna {ins_h} hai tu 😂"),
        ("hinglish", "tu yahan kyun aaya hai, {ins_h}"),
        ("hinglish", "isse koi baat mat karo, ye ek number ka {ins_h} hai"),
        ("hinglish", "tere jaisa {ins_h} maine nahi dekha, sab tera mazaak udate hain"),
        ("hinglish", "chup kar {ins_h}, tujhse koi baat nahi karna chahta"),
        ("hinglish", "tu kabhi pass nahi hoga, {ins_h}"),
        ("hinglish", "you are such a {ins_h}, sab log hasenge tujhpe"),
        ("hinglish", "nobody likes you yaar, tu bekar hai, group se nikal ja"),
    ],
    "threat": [
        ("en", "I will beat you up after school"),
        ("en", "watch your back, you will regret this"),
        ("en", "meet me behind the gate after class, you're done"),
        ("en", "I'm going to hurt you tomorrow, {ins}"),
        ("en", "stay away from school or i'll make you"),
        ("en", "just wait, i'll find you after the bell and you'll be sorry"),
        ("en", "i will make sure you pay for this, {ins}"),
        ("en", "you're dead if you tell the teacher"),
        ("hinglish", "tujhe school ke baad marunga"),
        ("hinglish", "tujhe dekh lunga, bachke rehna {ins_h}"),
        ("hinglish", "gate ke peeche aa, aaj tujhe nahi chhodunga"),
        ("hinglish", "kal aa school, tera hisaab kar dunga"),
        ("hinglish", "teacher ko bataya toh tujhe pitwa dunga"),
        ("hinglish", "tu dekh, tere saath bura hoga"),
        ("hinglish", "raasta rok ke tujhe sabak sikhaunga, {ins_h}"),
        ("hinglish", "i will beat you after school, bachke rehna"),
        ("en", "you'll see what happens when i catch you alone"),
        ("en", "i know where you live, be careful"),
        ("en", "next time you talk, i'll break your phone and more"),
        ("hinglish", "aaj ke baad tu school nahi aa payega, dekh lena"),
        ("hinglish", "tera haath tod dunga agar kuch bola toh"),
    ],
}


def fill(template: str, rng: random.Random) -> str:
    return template.format(
        n=rng.randint(1, 15),
        subject=rng.choice(SUBJECTS),
        ins=rng.choice(EN_INS),
        ins_h=rng.choice(HI_INS),
        light=rng.choice(LIGHT_HI),
        fr=rng.choice(FRIENDLY_EN),
        frh=rng.choice(FRIENDLY_HI),
        fig=rng.choice(FIGURATIVE),
    )


def add_noise(text: str, rng: random.Random) -> str:
    """Typical chat obfuscation: elongation, leetspeak, shouting, emoji, !!!"""
    words = text.split()
    if words and rng.random() < 0.25:  # elongation: stuuupid
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) > 2 and w.isalpha():
            j = rng.randrange(len(w))
            words[i] = w[:j] + w[j] * rng.randint(2, 4) + w[j + 1:]
    if words and rng.random() < 0.12:  # leetspeak inside a word: l0ser
        i = rng.randrange(len(words))
        w = words[i]
        swap = {"o": "0", "i": "1", "e": "3", "a": "4", "s": "5"}
        spots = [k for k in range(1, len(w) - 1) if w[k] in swap and w[k - 1].isalpha() and w[k + 1].isalpha()]
        if spots:
            k = rng.choice(spots)
            words[i] = w[:k] + swap[w[k]] + w[k + 1:]
    out = " ".join(words)
    r = rng.random()
    if r < 0.12:
        out = out.upper()
    elif r < 0.22:
        out = out.capitalize()
    if rng.random() < 0.15:
        out += rng.choice([" 😂", " 🙄", " 😡", " !!!", " 😒", "!!"])
    return out


def generate(per_class: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows, seen = [], set()
    for label, templates in TEMPLATES.items():
        count, attempts = 0, 0
        while count < per_class and attempts < per_class * 60:
            gi = attempts % len(templates)  # round-robin over templates
            attempts += 1
            lang, template = templates[gi]
            text = fill(template, rng)
            if rng.random() < 0.6:
                text = add_noise(text, rng)
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            rows.append({"text": text, "label": label, "lang": lang, "group": f"{label}|{lang}|{gi}"})
            count += 1
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    force_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(SAMPLE_DATA))
    args = parser.parse_args()

    df = generate(args.per_class, args.seed)
    SAMPLE_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} synthetic messages to {args.out}")
    print(df.groupby(["label", "lang"]).size().unstack(fill_value=0))
    print("\nExamples:")
    print(df.sample(8, random_state=1)[["text", "label"]].to_string(index=False))


if __name__ == "__main__":
    main()
