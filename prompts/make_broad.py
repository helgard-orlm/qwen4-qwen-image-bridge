# #669 broad open prompt set (for a public adapter): every prompt is generated here from our own word lists, no user prompts.
# Words of the 8 control prompts (cube, sphere, kite, bakery, newspaper, duck, bathtub, wizard, circus) are left out on purpose.
# usage: make_broad.py OUT.json N_TRAIN N_VAL SEED
import random, json, sys
out, NT, NV, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
random.seed(SEED)
W = lambda s: s.split()
objects = W("""teapot umbrella anchor accordion backpack banjo barrel basket bell bench binoculars blender bottle bucket cabinet camera
candle canoe carousel cauldron chair chandelier clock compass crown cup curtain dagger desk drum easel envelope fan feather fence flag
flashlight flute fork fountain globe glove goblet guitar hammer harp helmet hourglass jar kettle key ladder lamp lantern lock mailbox
map mask mirror mug necklace needle notebook oar padlock paintbrush pan parachute pencil piano pillow pipe pitcher plate pot puzzle
quill radio rake ring rocket rope saddle saxophone scale scissors scooter shield shovel skateboard sled sofa spoon stool suitcase sword
telescope tent thermometer throne tractor trophy trumpet tuba typewriter vase wagon wallet wardrobe watch wheel whistle windmill wrench
xylophone yacht zipper backpack bicycle motorcycle helicopter submarine bus truck ambulance airplane balloon drone robot computer laptop
phone television microphone headphones speaker keyboard printer refrigerator oven toaster microwave stove sink mattress bed blanket
towel bucket broom mop candlestick bookshelf drawer cushion carpet rug bowl tray jug bottle flask cork funnel magnet battery bulb
cable plug socket switch gear spring screw nail bolt hinge chain whip arrow bow spear cannon catapult cart sleigh raft kayak surfboard
skis snowboard tricycle stroller crib rocking-horse doll teddy-bear marble yo-yo spinning-top dice chessboard card deck coin medal
badge ribbon bouquet wreath garland basket hat scarf boot sneaker sandal umbrella cane crutch wheelchair""")
animals = W("""badger beaver bison camel cheetah chameleon crab crocodile deer donkey eagle flamingo frog gecko giraffe goat gorilla
hedgehog heron hippo hummingbird iguana kangaroo koala lemur leopard lizard llama lobster lynx meerkat moose octopus ostrich otter
panda parrot peacock pelican penguin pig rabbit raccoon rhino rooster salamander seal shark sheep snail sparrow squirrel swan tiger
toucan turtle walrus wolf zebra horse cow dog cat mouse rat bat owl crow pigeon goose chicken bee butterfly ant spider beetle
dragonfly ladybug whale dolphin jellyfish starfish seahorse squid fox bear lion elephant monkey sloth armadillo porcupine mole""")
food = W("""apple pear banana cherry grape lemon orange peach plum strawberry watermelon pineapple coconut avocado tomato cucumber
carrot potato onion garlic pepper pumpkin corn mushroom broccoli cabbage bread baguette croissant donut muffin pancake waffle cookie
cake pie pizza burger sandwich taco sushi noodles dumpling soup salad cheese egg sausage steak fish shrimp rice porridge honey jam
chocolate candy lollipop popcorn pretzel icecream milkshake coffee tea lemonade juice""")
people = ["a nurse", "a firefighter", "a baker", "a sailor", "a ballerina", "a farmer", "a knight", "a monk", "a pilot", "a clown",
          "a scientist", "a grandmother", "a grandfather", "a boy", "a girl", "a teenager", "twins", "a gardener", "a mechanic",
          "a judge", "a painter", "a musician", "a chef", "a fisherman", "a doctor", "a teacher", "a soldier", "a dancer",
          "an old woman", "a young man", "a child", "a family", "two friends", "a crowd of people", "a postman", "a shepherd"]
shapes = W("pyramid cylinder cone torus prism octahedron disc ring spiral star hexagon triangle square circle crescent arch column pillar block wedge egg ball heart arrow cross")
colors = W("red orange yellow green teal cyan blue navy purple violet magenta pink brown beige black white gray silver gold copper turquoise maroon olive lime crimson ivory emerald amber lavender")
materials = W("glass wooden marble metal plastic paper clay stone rubber velvet ice wax brass porcelain leather wool knitted cardboard concrete ceramic bronze crystal")
sizes = ["tiny", "small", "huge", "giant", "miniature", "tall", "short", "long", "round", "flat", "old", "new", "broken", "shiny", "dusty", "wet", "glowing"]
places = W("""kitchen|park|classroom|train-platform|greenhouse|frozen-lake|bamboo-forest|gas-station|laundromat|balcony|cave|bus-stop|
hospital-corridor|sand-dune|workshop|wooden-pier|attic|subway-car|carnival|tennis-court|vineyard|airport-gate|barn|desert|jungle|
beach|mountain-top|riverbank|swamp|meadow|harbor|city-square|alley|rooftop|bridge|tunnel|castle-courtyard|temple|church|mosque|
market|supermarket|library|museum|office|factory|farm|garden|playground|stadium|theater|concert-hall|space-station|moon-surface|
underwater-reef|volcano|glacier|waterfall|canyon|island|lighthouse-rock|snowy-village|night-city|rainy-street|foggy-forest""".replace('|', ' '))
places = [p.replace('-', ' ') for p in places]
prep = {"kitchen": "in", "park": "in", "classroom": "in", "greenhouse": "in", "cave": "in", "attic": "in", "subway car": "in",
        "barn": "in", "desert": "in", "jungle": "in", "swamp": "in", "meadow": "in", "harbor": "in", "alley": "in", "tunnel": "in",
        "temple": "in", "church": "in", "mosque": "in", "market": "at", "supermarket": "in", "library": "in", "museum": "in",
        "office": "in", "factory": "in", "garden": "in", "theater": "in", "concert hall": "in", "canyon": "in"}
def at(p): return f"{prep.get(p, 'on' if p in ('beach','mountain top','rooftop','bridge','island','moon surface','balcony','wooden pier','tennis court','sand dune','frozen lake','train platform') else 'at')} the {p}" if p not in ('night city', 'rainy street', 'foggy forest', 'snowy village', 'underwater reef', 'space station') else {'night city': 'in a city at night', 'rainy street': 'on a rainy street', 'foggy forest': 'in a foggy forest', 'snowy village': 'in a snowy village', 'underwater reef': 'on an underwater reef', 'space station': 'inside a space station'}[p]
rel = ["on top of", "next to", "behind", "under", "inside", "in front of", "to the left of", "to the right of", "leaning against", "between two", "above", "beside"]
nums = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "a dozen", "many", "a pair of"]
actions = ["running", "sleeping", "jumping", "reading", "dancing", "eating", "flying", "swimming", "singing", "painting", "cooking",
           "laughing", "crying", "climbing", "sitting", "standing", "waving", "fishing", "playing chess", "riding a bicycle", "holding an umbrella"]
words = W("""OPEN CLOSED SALE EXIT CAFE HOTEL PHARMACY MUSEUM GARAGE STATION LIBRARY CINEMA DINER MARKET BAR TAXI POLICE FLOWERS BOOKS
PIZZA SUSHI TOYS BARBER TICKETS PARKING DANGER SILENCE WELCOME FRESH BREAD COFFEE TEA HOME LOVE NORTH SOUTH ZOO PARK LAB STUDIO
GALLERY THEATER POST BANK REPAIR LAUNDRY JAZZ RADIO MOON STAR RIVER GARDEN HARBOR FARM SCHOOL CLINIC HOSTEL MOTEL BAZAAR""")
styles = ["", "photorealistic", "watercolor", "oil painting", "pixel art", "3d render", "ink drawing", "flat vector illustration",
          "macro photo", "film photo", "isometric view", "claymation", "low poly", "pencil sketch", "anime style", "children's book illustration",
          "cinematic still", "studio photo on a white background", "charcoal drawing", "stained glass", "mosaic", "papercut art", "comic book panel",
          "long exposure photo", "drone shot", "polaroid", "linocut print", "embroidery", "neon art", "art nouveau poster"]
light = ["", "at sunrise", "at sunset", "at night", "in fog", "in heavy rain", "in snow", "under harsh noon light", "in soft morning light", "lit by candles", "backlit", "in golden hour"]
ru = dict(
    obj=W("чайник зонт якорь гармонь рюкзак самовар фонарь компас корона свеча лодка часы ключ лампа глобус скрипка барабан трактор ракета ведро кресло шкаф велосипед автобус трамвай поезд самолёт телефон книга тетрадь карандаш стул стол окно дверь мост дом замок башня церковь мельница колодец забор"),
    an=W("ёж медведь лиса сова заяц волк кот пингвин жираф черепаха ворона лось олень белка собака лошадь корова коза слон тигр лев кит дельфин"),
    col=["красный", "синий", "зелёный", "жёлтый", "белый", "чёрный", "оранжевый", "фиолетовый", "серый", "золотой", "розовый", "коричневый"],
    pl=["на снегу", "в лесу", "на кухне", "у реки", "на крыше", "в поле", "на вокзале", "в библиотеке", "ночью в городе", "на берегу моря", "в горах", "на рынке", "в саду", "под дождём", "в пустыне"],
    w=["ХЛЕБ", "АПТЕКА", "КИНО", "ПОЧТА", "МОЛОКО", "ВЫХОД", "КАФЕ", "ЦВЕТЫ", "ТЕАТР", "РЫБА", "МУЗЕЙ", "БАНК", "ВОКЗАЛ", "ГОСТИНИЦА", "РЕМОНТ", "КНИГИ"],
    st=["акварель", "фотография", "масляная живопись", "детская иллюстрация", "пиксель-арт", "3D-рендер", "карандашный набросок", ""],
    num=[("Два", "кота"), ("Три", "ежа"), ("Четыре", "медведя"), ("Два", "пингвина"), ("Три", "зайца"), ("Пять", "яблок"), ("Шесть", "свечей"), ("Две", "лодки")])
uk = dict(obj=["чайник", "парасолька", "ліхтар", "годинник", "човен", "скрипка", "велосипед", "глечик", "вишиванка", "млин"],
          pl=["на снігу", "у лісі", "на кухні", "біля річки", "у полі", "на ринку", "у горах"], col=["червоний", "синій", "зелений", "жовтий", "білий"])
def A(w): return ("an " if w[0] in "aeiou" else "a ") + w
def S():
    s = random.choice(styles); l = random.choice(light)
    return "".join(f", {x}" for x in (l, s) if x)
def thing(): return random.choice(objects + animals + food + shapes).replace('-', ' ')
def adj(): return " ".join(random.sample([random.choice(colors), random.choice(materials), random.choice(sizes)], random.choice([1, 1, 2])))
def en():
    r = random.random()
    if r < .14: return f"{A(adj()+' '+thing()).capitalize()} {random.choice(rel)} {A(adj()+' '+thing())}, {at(random.choice(places))}{S()}."
    if r < .26: return f"{random.choice(nums).capitalize()} {random.choice(colors)} {random.choice(animals + food)}s {at(random.choice(places))}{S()}."
    if r < .38:
        w = random.choice(words) if random.random() < .65 else "".join(random.choice("ABCDEFGHIJKLMNOPRSTUVWZ") for _ in range(random.randint(3, 8)))
        w2 = random.choice(words)
        return random.choice([f'A shop sign that reads "{w}" above {A(random.choice(colors))} door{S()}.',
                              f'{A(random.choice(materials)).capitalize()} plaque with the word "{w}" engraved on it, close-up.',
                              f'A poster on a brick wall saying "{w} {w2}" in bold letters{S()}.',
                              f'A neon sign "{w}" glowing in a dark alley.', f'A handwritten note that says "{w.lower()}" on a table.',
                              f'A t-shirt with the text "{w}" printed on it, worn by {random.choice(people)}.'])
    if r < .52: return f"{random.choice(people).capitalize()} {random.choice(actions)} {at(random.choice(places))}, holding {A(adj()+' '+random.choice(objects).replace('-', ' '))}{S()}."
    if r < .62: return f"{A(adj()+' '+random.choice(animals)).capitalize()} {random.choice(actions)} next to {A(random.choice(objects).replace('-', ' '))}{S()}."
    if r < .72: return f"Close-up of {A(adj()+' '+random.choice(food))} on {A(random.choice(materials)+' plate')}, {random.choice(['top view', 'side view', 'shallow depth of field', 'soft shadows'])}{S()}."
    if r < .84:  # long, several clauses, like real prompts
        parts = [f"{A(adj()+' '+thing()).capitalize()} {at(random.choice(places))}",
                 f"{random.choice(people)} {random.choice(actions)} in the background",
                 f"{random.choice(colors)} and {random.choice(colors)} color palette",
                 random.choice(["wide angle", "close-up shot", "seen from above", "low angle view", "symmetrical composition", "rule of thirds"]),
                 random.choice(["highly detailed", "minimalist", "soft focus", "sharp focus", "grainy texture", "clean lines"])]
        random.shuffle(parts[1:]); return ", ".join(parts[:random.randint(3, 5)]) + f"{S()}."
    return f"{A(random.choice(materials)+' '+random.choice(shapes)).capitalize()} {random.choice(rel)} {A(random.choice(colors)+' '+random.choice(shapes))}, {random.choice(['studio photo', '3d render', 'minimalist poster'])}."
def rus():
    t = random.random()
    if t < .35: return f"{random.choice(ru['col']).capitalize()} {random.choice(ru['obj'])} {random.choice(ru['pl'])}, рядом {random.choice(ru['an'])}{(', ' + s) if (s := random.choice(ru['st'])) else ''}."
    if t < .55: return f"Вывеска с надписью «{random.choice(ru['w'])}» над {random.choice(['старой', 'синей', 'деревянной', 'стеклянной', 'красной'])} дверью."
    if t < .75: n, a = random.choice(ru['num']); return f"{n} {a} {random.choice(ru['pl'])}{(', ' + s) if (s := random.choice(ru['st'])) else ''}."
    if t < .88: return f"{random.choice(ru['an']).capitalize()} {random.choice(['спит', 'читает книгу', 'играет на скрипке', 'ест яблоко', 'смотрит на луну', 'бежит'])} {random.choice(ru['pl'])}."
    return f"{random.choice(uk['col']).capitalize()} {random.choice(uk['obj'])} {random.choice(uk['pl'])}, акварель."
ban = ("cube", "sphere", "kite", "bakery", "newspaper", "duck", "bathtub", "wizard", "circus", "цирк", "шатёр")
seen, res = set(), []
while len(res) < NT + NV:
    p = (rus() if random.random() < .2 else en()).replace(" ,", ",").replace("  ", " ")
    if p not in seen and not any(b in p.lower() for b in ban) and "(" not in p:
        seen.add(p); res.append(p)
json.dump({"train": res[:NT], "val": res[NT:]}, open(out, "w"), ensure_ascii=False, indent=0)
print(len(res), "ru/uk", sum(any(ord(c) > 1000 for c in p) for p in res)); print("\n".join(res[:15]))
