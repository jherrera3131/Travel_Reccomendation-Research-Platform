from src.generator import generate_itineraries

def count_for(b):
    itins = generate_itineraries(
        origin="AUS",
        destinations=["MIA","SAN","CUN"],
        window_start="2026-03-13",
        window_end="2026-03-16",
        budget=b,
        preferences={"climate":"warm","activities":["beach","food"],"crowding":"medium"}
    )
    return len(itins)

for b in [900, 1100, 1200, 1300, 1400, 1500, 1700, 2000]:
    print(b, count_for(b))