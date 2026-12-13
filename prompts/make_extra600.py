# #669 pilot: broad-vocabulary prompts for the Qwen4->Qwen-Image adapter. Test-set words (cube, sphere, KITE, BAKERY,
# newspaper, duck, bathtub, wizard) are excluded on purpose so the 8 control prompts stay a fair held-out check.
import random, json
random.seed(669)
objects = """teapot umbrella anchor accordion backpack banjo barrel basket bell bench binoculars blender bottle bucket
cabinet camera candle canoe carousel cauldron chair chandelier clock compass crown cup curtain dagger desk drum
easel envelope fan feather fence flag flashlight flute fork fountain frame globe glove goblet guitar hammer harp
helmet hourglass jar kettle key ladder lamp lantern lock mailbox map mask mirror mug necklace needle notebook oar
padlock paintbrush pan parachute pencil piano pillow pipe pitcher plate pot pumpkin puzzle quill radio rake ring
rocket rope saddle saxophone scale scissors scooter shield shovel skateboard sled sofa spoon stool suitcase sword
telescope tent thermometer throne tractor trophy trumpet tuba typewriter vase wagon wallet wardrobe watch wheel
whistle windmill wrench xylophone yacht zipper""".split()
animals = """badger beaver bison camel cheetah chameleon crab crocodile deer donkey eagle flamingo frog gecko giraffe goat
gorilla hedgehog heron hippo hummingbird iguana kangaroo koala lemur leopard lizard llama lobster lynx meerkat
moose octopus ostrich otter panda parrot peacock pelican penguin pig rabbit raccoon rhino rooster salamander seal
shark sheep snail sparrow squirrel swan tiger toucan turtle walrus wolf zebra""".split()
people = ["a nurse", "a firefighter", "a baker", "a sailor", "a ballerina", "a farmer", "a knight", "a monk", "a pilot",
          "a clown", "a scientist", "a grandmother", "a boy", "a teenager", "a twin pair", "a gardener", "a mechanic", "a judge"]
shapes = ["pyramid", "cylinder", "cone", "torus", "prism", "octahedron", "disc", "ring", "spiral", "star", "hexagon",
          "triangle", "square", "circle", "crescent", "arch", "column", "pillar", "block", "wedge", "egg", "ball"]
colors = ["red", "orange", "yellow", "green", "teal", "cyan", "blue", "navy", "purple", "violet", "magenta", "pink",
          "brown", "beige", "black", "white", "gray", "silver", "gold", "copper", "turquoise", "maroon", "olive", "lime"]
materials = ["glass", "wooden", "marble", "metal", "plastic", "paper", "clay", "stone", "rubber", "velvet", "ice", "wax", "brass", "porcelain"]
places = ["on a kitchen counter", "on a park bench", "in an empty classroom", "on a train platform", "in a greenhouse",
          "on a frozen lake", "in a bamboo forest", "at a gas station", "in a laundromat", "on a balcony", "in a cave",
          "at a bus stop", "in a hospital corridor", "on a sand dune", "in a workshop", "on a wooden pier", "in an attic",
          "in a subway car", "at a carnival", "on a tennis court", "in a vineyard", "at an airport gate", "in a barn"]
rel = ["on top of", "next to", "behind", "under", "inside", "in front of", "to the left of", "to the right of", "leaning against"]
nums = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "a dozen"]
words = """OPEN CLOSED SALE EXIT CAFE HOTEL PHARMACY MUSEUM GARAGE STATION LIBRARY CINEMA DINER MARKET BAR TAXI POLICE
FLOWERS BOOKS PIZZA SUSHI TOYS BARBER TICKETS PARKING DANGER SILENCE WELCOME FRESH BREAD COFFEE TEA HOME LOVE
NORTH SOUTH ZOO PARK LAB STUDIO GALLERY THEATER POST BANK REPAIR LAUNDRY BAKER JAZZ RADIO MOON STAR RIVER""".split()
styles = ["", ", photorealistic", ", watercolor", ", oil painting", ", pixel art", ", 3d render", ", ink drawing",
          ", flat vector illustration", ", macro photo", ", film photo", ", isometric view", ", claymation", ", low poly"]
ru_obj = ["чайник", "зонт", "якорь", "гармонь", "рюкзак", "самовар", "фонарь", "компас", "корона", "свеча", "лодка",
          "часы", "ключ", "лампа", "глобус", "скрипка", "барабан", "трактор", "ракета", "ведро", "кресло", "шкаф"]
ru_an = ["ёж", "медведь", "лиса", "сова", "заяц", "волк", "кот", "пингвин", "жираф", "черепаха", "ворона", "лось"]
ru_col = ["красный", "синий", "зелёный", "жёлтый", "белый", "чёрный", "оранжевый", "фиолетовый", "серый", "золотой"]
ru_pl = ["на снегу", "в лесу", "на кухне", "у реки", "на крыше", "в поле", "на вокзале", "в библиотеке", "ночью в городе"]
ru_w = ["ХЛЕБ", "АПТЕКА", "КИНО", "ПОЧТА", "МОЛОКО", "ВЫХОД", "КАФЕ", "ЦВЕТЫ", "ТЕАТР", "РЫБА"]
def A(w): return ("an " if w[0] in "aeiou" else "a ") + w
def one():
    r = random.random()
    st = random.choice(styles)
    if r < 0.22:
        a, b = random.sample(shapes + objects, 2)
        return f"{A(random.choice(colors)+' '+random.choice(materials)+' '+a).capitalize()} {random.choice(rel)} {A(random.choice(colors)+' '+b)}, {random.choice(places)}{st}."
    if r < 0.40:
        return f"{random.choice(nums).capitalize()} {random.choice(colors)} {random.choice(animals)}s {random.choice(places)}{st}."
    if r < 0.55:
        w = random.choice(words) if random.random() < .7 else "".join(random.choice("ABCDEFGHIJKLMNOPRSTUVWZ") for _ in range(random.randint(3, 7)))
        w2 = random.choice(words)
        return random.choice([f'A shop sign that reads "{w}" above a {random.choice(colors)} door{st}.',
                              f'A {random.choice(materials)} plaque with the word "{w}" engraved on it, close-up.',
                              f'A poster on a brick wall saying "{w} {w2}" in bold letters.',
                              f'A neon sign "{w}" glowing in a dark alley{st}.'])
    if r < 0.72:
        return f"{random.choice(people).capitalize()} holding {A(random.choice(objects))}, {random.choice(places)}{st}."
    if r < 0.85:
        return f"{A(random.choice(materials)+' '+random.choice(objects)).capitalize()} and {A(random.choice(colors)+' '+random.choice(animals))} {random.choice(places)}{st}."
    t = random.random()
    if t < .4:
        return f"{random.choice(ru_col).capitalize()} {random.choice(ru_obj)} {random.choice(ru_pl)}, рядом {random.choice(ru_an)}."
    if t < .7:
        return f"Вывеска с надписью «{random.choice(ru_w)}» над {random.choice(['старой', 'синей', 'деревянной', 'стеклянной'])} дверью."
    return f"{random.choice(['Два', 'Три', 'Четыре'])} {random.choice(['кота', 'ежа', 'медведя', 'пингвина', 'зайца'])} {random.choice(ru_pl)}, акварель."
seen = set()  # the original run also skipped texts of an earlier private set; the shipped extra600.json is the result
out = []
while len(out) < 660:
    p = one().replace(" ,", ",")
    if p not in seen and p not in out and "(" not in p: out.append(p)
json.dump({"extra": out[:600], "fresh": out[600:]}, open("prompts.json", "w"), ensure_ascii=False, indent=0)
print(len(out)); print("\n".join(out[:12]))
