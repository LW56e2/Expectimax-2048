import c2048

# 1. Initialize the C++ lookup tables (Do this ONCE at the start of your program)
c2048.init_tables()
print("Tables initialized successfully!")

# 2. Let's create a fake board hash representing a row with tiles: 2, 2, 0, 0
# Remember: powers of 2. So tile 2 is power 1.
# In bits: (1 << 0) | (1 << 4) = 1 | 16 = 17
test_board = 17

# 3. Ask C++ to move it left
result = c2048.move_left(test_board)

# The result should now represent 4, 0, 0, 0 (power 2 in the first slot)
# In bits: (2 << 0) = 2
print(f"Original board hash: {test_board}")
print(f"Board hash after moving left: {result}")