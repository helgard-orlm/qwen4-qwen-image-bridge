# #669 «вибростол» (one concept from several sides) vs «разброс» (many concepts once), SAME text budget (400 each).
# Concepts are fresh nouns absent from every earlier training text. Test contexts use templates never seen in training.
import json, random
random.seed(6692)
nouns = json.load(open('fresh_nouns.json')); random.shuffle(nouns)
shared, s_only, unseen = nouns[:80], nouns[80:400], nouns[400:]
TR = ["A {c} on a wooden table, studio photo.", "A close-up photo of a {c}.", "A person holding a {c} in a park.",
      "A {c} in the middle of a busy street at night.", "A pencil sketch of a {c}.", "Three {c}s lined up in a row.",
      "An old rusty {c} in an attic.", "A {c} floating in the sky above the clouds.", "A child's drawing of a {c} with crayons.",
      "A {c} made of glass, glowing softly.", "A {c} in the snow, winter landscape.", "A huge {c} towering over a small village."]
TE = ["A {c} lying on the beach at sunset, watercolor.", "A museum display with a {c} under a spotlight.",
      "A cartoon {c} with big eyes, children's book illustration.", "A {c} in a cozy kitchen, warm light."]
V = [t.format(c=c) for c in shared for t in random.sample(TR, 5)]
S = [random.choice(TR).format(c=c) for c in shared + s_only]
T1 = [t.format(c=c) for c in shared for t in random.sample(TE, 2)]
T2 = [random.choice(TE).format(c=c) for c in random.sample(s_only, 120)]
T3 = [t.format(c=c) for c in unseen for t in random.sample(TE, 2)]
conc = {p: c for c in nouns for p in V + S + T1 + T2 + T3 if (' ' + c + ' ' in ' ' + p.replace(',', ' ').replace('.', ' ').replace("'", ' ') + ' ') or (' ' + c + 's ' in ' ' + p.replace(',', ' ').replace('.', ' ') + ' ')}
json.dump({"vib": V, "spread": S, "t1_depth": T1, "t2_breadth": T2, "t3_unseen": T3, "concept": conc}, open('vib.json', 'w'), ensure_ascii=False, indent=0)
print({k: len(v) for k, v in [("vib", V), ("spread", S), ("t1", T1), ("t2", T2), ("t3", T3)]}, 'concept map', len(conc))
print(V[:5], S[:3], T3[:2])
