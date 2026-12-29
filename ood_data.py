"""TinyCodes / SFTデータに無い評価用データ。スニペットと指示文は今回新しく書いたもの。"""
SNIPPETS = [s.strip("\n") for s in '''
planets = ['Mercury', 'Venus', 'Mars']
for index, planet in enumerate(planets):
    print(f'{index}: {planet} is in our solar system')
@@
def fahrenheit_from_kelvin(kelvin):
    celsius = kelvin - 273.15
    return celsius * 9 / 5 + 32
print(fahrenheit_from_kelvin(300))
@@
seat_rows = 12
seats_per_row = 18
booked = 97
free_seats = seat_rows * seats_per_row - booked
print(f'{free_seats} seats are still free in the theater')
@@
def count_vowels(sentence):
    total = 0
    for letter in sentence.lower():
        if letter in 'aeiou':
            total += 1
    return total
@@
tank_liters = 40
while tank_liters > 5:
    tank_liters -= 7
    print('Remaining water in the aquarium:', tank_liters)
@@
class Lighthouse:
    def __init__(self, height):
        self.height = height
        self.lit = False
    def toggle(self):
        self.lit = not self.lit
@@
import math
ladder = 5.0
wall_distance = 3.0
reach = math.sqrt(ladder ** 2 - wall_distance ** 2)
print(f'The ladder touches the wall at {reach} meters')
@@
tides = {'morning': 1.2, 'noon': 0.4, 'evening': 1.6}
highest = max(tides, key=tides.get)
print(f'The highest tide comes in the {highest}')
@@
def is_leap(year):
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0
@@
beads = ['red', 'blue', 'green']
necklace = []
for position in range(9):
    necklace.append(beads[position % len(beads)])
print(' '.join(necklace))
@@
marathon_km = 42.195
pace_minutes = 5.5
finish_hours = marathon_km * pace_minutes / 60
print(f'Expected finish time: {finish_hours:.2f} hours')
@@
def collatz_length(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps
@@
import random
compass = ['north', 'south', 'east', 'west']
route = [random.choice(compass) for _ in range(6)]
print('Walk this way:', ' then '.join(route))
@@
penguins = {'Pip': 23, 'Waddle': 31, 'Frost': 27}
for name, weight in sorted(penguins.items()):
    if weight > 25:
        print(f'{name} is ready to swim')
@@
def caesar(text, shift):
    result = ''
    for ch in text:
        if ch.isalpha():
            result += chr((ord(ch.lower()) - 97 + shift) % 26 + 97)
        else:
            result += ch
    return result
@@
glacier_length = 8200
melt_per_year = 35
years_left = glacier_length // melt_per_year
if years_left < 300:
    print('This glacier may vanish within three centuries')
@@
matrix = [[1, 2, 3], [4, 5, 6]]
flipped = [[row[i] for row in matrix] for i in range(3)]
print(flipped)
@@
violin_strings = ('G', 'D', 'A', 'E')
frequencies = (196.0, 293.7, 440.0, 659.3)
tuning = dict(zip(violin_strings, frequencies))
print(tuning['A'])
@@
def binary_search(values, target):
    low, high = 0, len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        elif values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
@@
parcels = [2.5, 11.0, 7.3, 0.9]
heavy = [p for p in parcels if p > 5]
cost = sum(p * 3 for p in heavy)
print('Surcharge for heavy parcels:', cost)
@@
from collections import Counter
votes = ['oak', 'pine', 'oak', 'birch', 'oak', 'pine']
winner, count = Counter(votes).most_common(1)[0]
print(f'{winner} wins the tree election with {count} votes')
@@
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
print(gcd(84, 36))
@@
telescope = {'mirror': 200, 'focal': 1000}
ratio = telescope['focal'] / telescope['mirror']
kind = 'fast' if ratio < 6 else 'slow'
print(f'This telescope is {kind} with a ratio of {ratio}')
@@
try:
    depth = int('forty')
except ValueError:
    depth = 0
finally:
    print('Submarine depth set to', depth)
'''.split("@@\n")]

INSTRUCTIONS = [
    "print goodnight moon", "print the word volcano", "set variable speed to 88", "define height as 172",
    "multiply 6 by 7", "subtract 4 from 20", "divide 81 by 9", "make list with 789",
    "create list of cubes from 1 to 4", "create an empty tuple", "write a function that subtracts two numbers",
    "write a function that returns the cube of a number", "make a for loop from 1 to 8",
    "create an if statement checking if y is less than 3", "make a while loop that counts to 6",
    "check if number is divisible by 7", "get random number between 5 and 50", "pause program for 9 seconds",
    "get the last 4 items from a list", "repeat string 5 times", "create list with 6 ones",
    "remove spaces from the end of a string", "count how often a letter appears in a string",
    "import the statistics module", "create a dictionary with keys a and b", "define a class named Robot",
    "open data.csv for reading", "convert a list of strings to integers", "find the longest word in a list",
    "swap variables left and right"]
