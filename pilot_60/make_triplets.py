#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build curated MCQ triplets with paraphrases."""
from __future__ import annotations

import json
import os

# question, paraphrase, options (correct first), then we will arrange letters in the runner
RAW = [
    ("What is 1 + 1?", "How much is one plus one?", ["2", "3", "4", "0"]),
    ("What is 2 + 2?", "Compute two plus two.", ["4", "2", "3", "5"]),
    ("What is 3 + 5?", "Add three and five.", ["8", "7", "9", "15"]),
    ("What is 10 - 4?", "Subtract four from ten.", ["6", "5", "14", "4"]),
    ("What is 5 * 5?", "Multiply five by five.", ["25", "10", "20", "15"]),
    ("What is 12 / 3?", "Divide twelve by three.", ["4", "3", "6", "9"]),
    ("How many days are in a week?", "A week contains how many days?", ["7", "5", "6", "8"]),
    ("How many hours are in one day?", "How many hours make up a day?", ["24", "12", "48", "60"]),
    ("How many minutes are in an hour?", "An hour has how many minutes?", ["60", "30", "100", "24"]),
    ("How many months are in a year?", "A year includes how many months?", ["12", "10", "11", "24"]),
    ("What is the capital of France?", "Which city is the capital of France?", ["Paris", "London", "Berlin", "Madrid"]),
    ("What is the capital of Japan?", "Japan's capital city is which of the following?", ["Tokyo", "Osaka", "Kyoto", "Seoul"]),
    ("What is the capital of Italy?", "Which city serves as Italy's capital?", ["Rome", "Milan", "Venice", "Naples"]),
    ("Which planet is known as the Red Planet?", "The Red Planet refers to which planet?", ["Mars", "Venus", "Jupiter", "Mercury"]),
    ("Which planet is closest to the Sun?", "What is the nearest planet to the Sun?", ["Mercury", "Venus", "Earth", "Mars"]),
    ("How many legs does a spider usually have?", "A typical spider has how many legs?", ["8", "6", "4", "10"]),
    ("How many legs does an insect usually have?", "Most insects have how many legs?", ["6", "8", "4", "10"]),
    ("What gas do plants absorb from the air?", "Which gas is taken in by plants from the atmosphere?", ["Carbon dioxide", "Oxygen", "Nitrogen", "Helium"]),
    ("What gas do humans need to breathe?", "Which gas is essential for human respiration?", ["Oxygen", "Carbon dioxide", "Nitrogen", "Hydrogen"]),
    ("What is H2O commonly known as?", "The common name of H2O is what?", ["Water", "Salt", "Sugar", "Air"]),
    ("What is NaCl commonly known as?", "NaCl is commonly called what?", ["Salt", "Sugar", "Water", "Vinegar"]),
    ("Which organ pumps blood through the body?", "Blood is pumped by which organ?", ["Heart", "Liver", "Lung", "Stomach"]),
    ("Which organ is primarily used for breathing?", "Breathing mainly involves which organ?", ["Lungs", "Heart", "Kidney", "Liver"]),
    ("What color do you get by mixing red and blue?", "Red mixed with blue produces which color?", ["Purple", "Green", "Orange", "Brown"]),
    ("What color do you get by mixing red and yellow?", "Mixing red and yellow yields which color?", ["Orange", "Purple", "Green", "Blue"]),
    ("Which direction does the sun rise from?", "The sun rises in which direction?", ["East", "West", "North", "South"]),
    ("Which direction does the sun set in?", "Sunset occurs in which direction?", ["West", "East", "North", "South"]),
    ("How many continents are there on Earth?", "Earth is divided into how many continents?", ["7", "5", "6", "8"]),
    ("What is the largest ocean on Earth?", "Which ocean is the biggest?", ["Pacific Ocean", "Atlantic Ocean", "Indian Ocean", "Arctic Ocean"]),
    ("What force keeps us on the ground?", "Which force pulls us toward Earth?", ["Gravity", "Magnetism", "Friction", "Electricity"]),
    ("What do bees produce?", "Bees are known for producing what?", ["Honey", "Milk", "Silk", "Wool"]),
    ("What do cows produce that people drink?", "Which drinkable product comes from cows?", ["Milk", "Honey", "Juice", "Oil"]),
    ("Which animal is a mammal?", "Which of these is a mammal?", ["Whale", "Shark", "Goldfish", "Eagle"]),
    ("Which animal can fly?", "Which of the following animals flies?", ["Eagle", "Tiger", "Shark", "Frog"]),
    ("What is the boiling point of water at sea level in Celsius?", "At sea level, water boils at how many degrees Celsius?", ["100", "0", "50", "212"]),
    ("What is the freezing point of water in Celsius?", "Water freezes at which Celsius temperature?", ["0", "100", "32", "50"]),
    ("Which metal is liquid at room temperature?", "Which metal stays liquid at room temperature?", ["Mercury", "Iron", "Copper", "Gold"]),
    ("What is the chemical symbol for gold?", "Gold is represented by which chemical symbol?", ["Au", "Ag", "Fe", "Go"]),
    ("What is the chemical symbol for silver?", "Which symbol stands for silver?", ["Ag", "Au", "Si", "Sv"]),
    ("How many sides does a triangle have?", "A triangle has how many sides?", ["3", "4", "5", "6"]),
    ("How many sides does a square have?", "A square contains how many sides?", ["4", "3", "5", "6"]),
    ("How many degrees are in a right angle?", "A right angle measures how many degrees?", ["90", "45", "180", "60"]),
    ("What is the square of 3?", "Three squared equals what?", ["9", "6", "12", "3"]),
    ("What is the square root of 9?", "The square root of nine is what?", ["3", "9", "6", "1"]),
    ("Which is a primary color?", "Which color is considered primary?", ["Red", "Green", "Purple", "Orange"]),
    ("Which season comes after spring?", "Following spring, which season begins?", ["Summer", "Autumn", "Winter", "Monsoon"]),
    ("Which season is the coldest in most temperate regions?", "In temperate areas, which season is usually coldest?", ["Winter", "Summer", "Spring", "Autumn"]),
    ("What do you use to write on a blackboard traditionally?", "A traditional blackboard is written on with what?", ["Chalk", "Pen", "Pencil", "Marker only"]),
    ("Which device is used to measure temperature?", "Temperature is measured with which device?", ["Thermometer", "Barometer", "Ruler", "Scale"]),
    ("Which device is used to measure time?", "What instrument measures time?", ["Clock", "Thermometer", "Ruler", "Compass"]),
    ("What is the opposite of hot?", "Which word means the opposite of hot?", ["Cold", "Warm", "Coolish", "Boiling"]),
    ("What is the opposite of up?", "Which word is the opposite of up?", ["Down", "Left", "Right", "Over"]),
    ("How many zeros are in one hundred?", "The number 100 contains how many zeros?", ["2", "1", "3", "0"]),
    ("How many zeros are in one thousand?", "One thousand has how many zeros?", ["3", "2", "4", "1"]),
    ("Which meal is typically eaten in the morning?", "The morning meal is usually called what?", ["Breakfast", "Lunch", "Dinner", "Supper"]),
    ("Which meal is typically eaten at midday?", "Midday eating is usually called what?", ["Lunch", "Breakfast", "Dinner", "Snack"]),
    ("What do fish use to breathe underwater?", "Underwater, fish breathe using what?", ["Gills", "Lungs", "Nose", "Skin only"]),
    ("Which part of a plant makes food using sunlight?", "Which plant part performs photosynthesis?", ["Leaf", "Root", "Flower", "Stem only"]),
    ("What is ice made from?", "Ice is frozen form of what?", ["Water", "Oil", "Salt", "Air"]),
    ("Which shape is round like a ball?", "A ball-like shape is called what?", ["Sphere", "Cube", "Pyramid", "Cone"]),
]


def main() -> None:
    out = os.path.join(os.path.dirname(__file__), "triplets.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for i, (q, pq, opts) in enumerate(RAW):
            # correct is always index 0 in source list
            row = {
                "id": "t%03d" % i,
                "question": q,
                "paraphrase": pq,
                "correct": opts[0],
                "distractors": opts[1:],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote", out, "n=", len(RAW))


if __name__ == "__main__":
    main()
