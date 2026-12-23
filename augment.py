"""Synthetic training examples. Never combine clauses across data partitions."""
import random
import re

TOPICS = """storefront,cart,help center,invoice,delivery route,credit balance,profile,subscription,returns page,order log,loyalty program,shipping policy,item description,notification,barcode,refund request,brand,store locator,calendar,account menu,review section,product video,warehouse address,membership,discount,tracking page,price tag,contact form,pickup time,registration process,catalog,sign in screen,confirmation message,seller page,purchase history,checkout process,order number,packaging,delivery schedule,charge,product information,return policy,printout,frequent buyer program,cart total,billing info,price list,email address,order form,payment method""".split(",")
OBJECTS = """ink cartridges,jeans,apples,shampoo,socks,pens,gift cards,speakers,cat food,diapers,snacks,furniture,light bulbs,plane tickets,vitamins,toys,school books,storage boxes,coffee,shoes,stationery,towels,sports equipment,tea bags""".split(",")
FACTS = [
    "There is a link to the {} in my email", "The {} is displayed on the left",
    "I checked my {} today", "I contacted them about the {}", "This page contains the {}",
    "I saw the {} in the app", "There are two options for the {}",
    "I am looking at the {}", "I used the {} last week", "How do I find the {}?",
    "I took a picture of the {}", "My {} was updated yesterday",
    "The {} has changed since last year", "This is my first time using the {}",
    "They sent me a copy of the {}", "Is the {} available in the UK?",
    "I don't feel strongly about the {}", "The {} is neither good nor bad",
    "I have no opinion about the {}", "The {} is pretty standard",
    "The {} is just okay", "The {} seems ordinary", "I'd give the {} a 3 out of 5",
    "I'm undecided about the {}", "The {} is average", "The {} is as expected",
    "I feel neutral about the {}", "There is nothing special about the {}",
    "The {} is unchanged", "I haven't decided what I think of the {}",
    "My {} is under a different name", "The {} can be viewed online",
    "You can change the {} in settings", "I use the same {} for both accounts",
    "My {} is in English", "I printed the {} for my records",
    "I was asked to confirm the {}", "That is the default {}",
    "The {} is the one from last month", "The {} also appears on the website",
]
ORDERS = [
    "I buy {} once a month", "I placed an order for {} on Tuesday", "They sell {} here",
    "The package contains {}", "I use it to buy {}", "I paid for the {} by card",
    "My {} arrived at 2 pm", "The {} come in three sizes", "I received the {} by mail",
    "They shipped my {} on the weekend", "We ordered {} from the same supplier",
    "The sales tax on {} is included", "The {} were delivered as scheduled",
    "I purchased {} with my phone", "My last purchase was {}",
    "I usually order {} for the office", "There are four kinds of {} available",
    "I have been buying {} since March", "I found {} in the shopping section",
    "I selected the option to collect the {} in person",
]

# Standalone polarity probes also provide clauses for the mixed examples.
PRAISE = """they are easy to reach|outstanding support|ordering couldn't be easier|best value around|wonderful selection|delicious fresh fruit|I love the app|the staff are so helpful|my issues were resolved|I am satisfied with everything|no complaints at all|it never lets me down|I had no problems|the interface is lovely|the driver was kind|it saved me time|it works flawlessly|the quality is amazing|much faster than before|ideal for busy parents|delivery was prompt|the price is very reasonable|the item was just right|it fits perfectly|I'm impressed|the sound is crystal clear|they gave me a free upgrade|the service is excellent|it looks great|the instructions are clear|I enjoy the features|it's very reliable|I highly recommend this|super convenient|I couldn't be happier|it arrived ahead of schedule|there are no ads|the size is accurate|the team fixed it immediately|great customer care""".split("|")
COMPLAINTS = """the app is broken|my account is locked|it is useless|the buttons don't work|the device stopped working|too many errors|the screen is unreadable|returns are difficult|my order got canceled|the seller was dishonest|the site is down|I hate waiting|payments keep failing|the delivery was delayed|the staff ignored me|the product was damaged|the quality is poor|the price is too high|I can't log in|tracking is inaccurate|support won't help|I got the wrong item|the item was missing|the box was open|there are ads everywhere|the colors faded|it would not load|the material feels cheap|they sent me a different model|it's extremely frustrating|I had a terrible experience|it keeps crashing|the battery dies quickly|I never received it|it's not worth the money|the instructions are confusing|the service was awful|the driver was careless|I had to call twice|shipping takes ages""".split("|")
JOINS = [" but ", " although ", ", ", ". ", " and ", " yet ", " while ", "; ", " despite the fact that ", ". However, "]


def extra(name,rows):
    from four_data import SPLITS
    group = SPLITS.index(name)
    rng = random.Random(314 + group)
    def belongs(i):
        return i%10 == group if group else i%10 not in (1,2,3)
    for patterns, nouns in [(FACTS,TOPICS),(ORDERS,OBJECTS)]:
        for i,pattern in enumerate(patterns):
            if belongs(i):
                for noun in rng.sample(nouns,min(22,len(nouns))):
                    yield pattern.format(noun)+".","neutral","factual"
    clauses = []
    for label,probes in [("positive",PRAISE),("negative",COMPLAINTS)]:
        sample = [p for i,p in enumerate(probes) if belongs(i)]
        for p in sample:
            yield p,label,"polarity"
        real = [s.strip(" .!?") for s,l,src in rows if l==label and src=="aspect"
                and 3<=len(s.split())<=11 and not re.search(r"\b(but|though|yet)\b",s,re.I)]
        clauses.append(sample*4 + real)
    for _ in range(900 if not group else 110):
        a,b = [rng.choice(pool) for pool in clauses]
        if rng.random()<.5:
            a,b = b,a
        yield a+rng.choice(JOINS)+b,"mixed","composed"
