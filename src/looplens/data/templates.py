"""Domain definitions and template families for Stage 1.

Every explicit template ends its clause with the semantic word {X}; the generator then
appends the fixed neutral suffix FIXED_SUFFIX (identical tokens for every class), so
P1 = last token of {X} and P2 = last token of the suffix carries no lexical label cue.
No template mentions any other class word of its domain.
"""
import random

FIXED_SUFFIX = ", according to the notes."

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
INTEGERS = [str(i) for i in range(20)]
# 12 single-token (with leading space) labels from unrelated categories; no natural order.
SYMBOLS = ["Apple", "River", "Hammer", "Tiger", "Silver", "Planet", "Garden", "Rocket", "Falcon",
           "Basket", "Willow", "Thunder"]


def symbol_cycle(seed: int = 20261218):
    """Fixed random single 12-cycle used as the symbol editing rule (stored in the manifest)."""
    order = SYMBOLS[:]
    random.Random(seed).shuffle(order)
    return {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}, order


def successor_map(domain: str):
    if domain == "weekday":
        c = WEEKDAYS
    elif domain == "month":
        c = MONTHS
    elif domain == "integer":
        c = INTEGERS
    elif domain == "symbol":
        return symbol_cycle()[0]
    else:
        raise ValueError(domain)
    return {c[k]: c[(k + 1) % len(c)] for k in range(len(c))}


CLASSES = {"weekday": WEEKDAYS, "month": MONTHS, "integer": INTEGERS, "symbol": SYMBOLS}

NAMES = ["Alice", "Bruno", "Carmen", "Dmitri", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jamal",
         "Kenji", "Laura", "Mateo", "Nadia", "Omar", "Priya", "Quentin", "Rosa", "Sven", "Tara",
         "Umberto", "Vera", "Wei", "Yusuf", "Zara", "Aisha", "Boris", "Chloe", "Diego", "Freya",
         "Gustav", "Helena", "Ivan", "Julia", "Kofi", "Lena", "Marco", "Noor", "Oscar", "Paula"]
CITIES = ["Lisbon", "Denver", "Osaka", "Nairobi", "Toronto", "Krakow", "Lima", "Oslo", "Austin",
          "Dublin", "Seoul", "Porto", "Hanoi", "Zurich", "Perth", "Bogota", "Glasgow", "Tallinn",
          "Accra", "Leeds", "Quito", "Vienna", "Cairo", "Boston", "Malmo", "Nantes", "Calgary", "Turin"]

EXPLICIT = {
    "weekday": [
        "{name}'s dentist appointment is on {X}",
        "The farmers market in {city} opens every {X}",
        "The quarterly review meeting has been moved to {X}",
        "{name} always goes swimming on {X}",
        "The public library in {city} is closed on {X}",
        "Our team's weekly planning call happens on {X}",
        "The package from {city} should arrive on {X}",
        "{name} said the concert tickets are for {X}",
        "The garbage truck comes down {name}'s street on {X}",
        "The final exam for the chemistry course falls on {X}",
        "The ferry to the island only runs on {X}",
        "{name} scheduled the job interview for {X}",
        "The museum in {city} offers free entry on {X}",
        "My evening yoga class was rescheduled to {X}",
        "The bakery on the corner bakes fresh rye bread every {X}",
        "{name}'s flight to {city} departs on {X}",
        "The book club meets at {name}'s house on {X}",
        "The software update will be released on {X}",
        "According to the calendar, the office party is on {X}",
        "{name} visits their grandmother every {X}",
        "The chess tournament in {city} starts on {X}",
        "Rent for the apartment is due on {X}",
        "The night shift at the hospital begins on {X}",
        "{name} promised to return the borrowed ladder on {X}",
        "The city council in {city} votes on the budget on {X}",
        "The charity run through {city} is held on {X}",
        "The plumber can only come by on {X}",
        "{name}'s birthday dinner was planned for {X}",
        "Volunteers clean the beach near {city} every {X}",
        "The science fair judging takes place on {X}",
        "The new bridge in {city} officially opens on {X}",
        "{name} has piano lessons every {X}",
    ],
    "month": [
        "{name} was born in {X}",
        "The street festival in {city} takes place every {X}",
        "The company's fiscal year ends in {X}",
        "{name} plans to move to {city} in {X}",
        "The trees along the river usually change color in {X}",
        "Our wedding anniversary is in {X}",
        "The new hardware store in {city} opened in {X}",
        "{name} started working at the bakery in {X}",
        "The school's science olympiad is held in {X}",
        "The lease on the apartment expires in {X}",
        "The research grant was awarded in {X}",
        "{name} finished writing the novel in {X}",
        "The museum in {city} will reopen in {X}",
        "The annual budget report is published in {X}",
        "The migrating geese return to the lake in {X}",
        "{name}'s passport expires in {X}",
        "The football season in {city} kicks off in {X}",
        "The bridge repairs are scheduled to finish in {X}",
        "The vineyard near {city} harvests its grapes in {X}",
        "{name} adopted a puppy in {X}",
        "The conference in {city} is planned for {X}",
        "The tax documents had to be submitted in {X}",
        "The orchestra's tour begins in {X}",
        "{name} graduated from university in {X}",
        "The first issue of the magazine appeared in {X}",
        "The train line to {city} was completed in {X}",
        "The garden club holds its plant sale in {X}",
        "{name} will start the new job in {X}",
        "The mayoral election in {city} is expected in {X}",
        "Prices at the fish market usually rise in {X}",
        "The renovation of the old library began in {X}",
        "{name}'s favorite month has always been {X}",
    ],
    "integer": [
        "{name}'s locker number is {X}",
        "The final score of the match in {city} was {X}",
        "The thermometer on the porch read {X}",
        "The bus that stops near {name}'s house is route {X}",
        "The answer to the last puzzle was {X}",
        "The counter on the machine showed {X}",
        "{name} wrote down the number {X}",
        "The guest from {city} was given room {X}",
        "The goalkeeper's jersey had the number {X}",
        "The dial on the old radio was turned to {X}",
        "The teacher asked us to read page {X}",
        "The train to {city} leaves from platform {X}",
        "{name} rolled the dice and got a total of {X}",
        "The elevator stopped at floor {X}",
        "The code on the luggage tag ended with {X}",
        "The lucky number that {name} picked was {X}",
        "The flight to {city} boards at gate {X}",
        "The volume on the speaker was set to {X}",
        "The level that {name} reached in the game was {X}",
        "The table reserved for {name} is table {X}",
        "The chapter we discussed in class was chapter {X}",
        "The visitor's parking spot is spot {X}",
        "The ticket in {name}'s pocket showed seat {X}",
        "The scale in the kitchen displayed {X}",
        "The exercise on the worksheet was problem {X}",
        "The house that {name} rented in {city} is number {X}",
        "The timer on the oven showed {X}",
        "The news was playing on channel {X}",
        "The swimmer from {city} was assigned lane {X}",
        "The badge on {name}'s jacket displayed the number {X}",
        "The rating the critic gave the film was {X}",
        "The atlases are kept on shelf {X}",
    ],
    "symbol": [
        "The code name for {name}'s project is {X}",
        "The password written on the sticky note was {X}",
        "The label on the crate shipped to {city} reads {X}",
        "The team from {city} picked the mascot {X}",
        "The secret word for tonight's meeting is {X}",
        "{name} named the new sailboat {X}",
        "The call sign of the pilot from {city} is {X}",
        "The file on the desktop was renamed to {X}",
        "The wireless network in the cafe is called {X}",
        "{name}'s username on the forum is {X}",
        "The stamp on the envelope said {X}",
        "The military operation was given the codename {X}",
        "The robot that {name} built is called {X}",
        "The tag on the suitcase from {city} reads {X}",
        "The keyword for the treasure hunt is {X}",
        "The sign above the workshop door says {X}",
        "{name} chose the nickname {X}",
        "The server in the basement is named {X}",
        "The brand printed on the box was {X}",
        "The horse that won the race in {city} was {X}",
        "The answer to the riddle was {X}",
        "The cat that lives with {name} is called {X}",
        "The ship docked in {city} is named {X}",
        "The word engraved on the ring was {X}",
        "The village's old inn is known as {X}",
        "{name} typed the word {X}",
        "The hiking trail near {city} is known as {X}",
        "The motto on the banner was simply {X}",
        "The band that {name} likes is called {X}",
        "The prototype was labeled {X}",
        "The restaurant on the corner is called {X}",
        "The phrase {name} whispered was {X}",
    ],
}

# Implicit semantic subset: label = successor of the mentioned item; the label never appears in the input.
IMPLICIT = {
    "weekday": [
        "Today is {X}. Tomorrow is",
        "If today is {X}, then tomorrow will be",
        "{name} said that today is {X}, so tomorrow is",
        "The day after {X} is",
        "In a normal week, {X} is always followed by",
        "Yesterday was {X}, which means today is",
        "In the week, the day that comes right after {X} is",
        "We arrived on {X} and left the following day, on",
        "The store is closed on {X} and reopens the next day, on",
        "One day after {X} comes",
        "{name} worked on {X} and rested the next day, which was",
        "The deadline was {X}, but it was extended by one day to",
    ],
    "month": [
        "The month after {X} is",
        "In the calendar, {X} is followed by",
        "If this month is {X}, next month is",
        "{name} said that last month was {X}, so this month is",
        "The project started in {X} and ended the following month, in",
        "One month after {X} comes",
        "In the calendar, the month that comes right after {X} is",
        "Last month was {X}, which means this month is",
        "The exhibition closes at the end of {X}, and the next one opens in",
        "We moved in {X}, and the furniture arrived one month later, in",
        "The month that follows {X} is",
        "{name} applied in {X} and got the answer the next month, in",
    ],
}
