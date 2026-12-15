# Hotel program

Runs the pretend hotel through the API. Written in Python and run in Google Colab on a CPU.

- `hotel.py` is the program that ran during the final run, including the lift-rule change I made by hand at about 16:10 hotel time.
- `hotel_colab.ipynb` is the notebook. Its program cell does not contain the lift-rule change.
- Rooms, cleaning, repairs and replies are decided by plain rules. A small local model (qwen2.5:1.5b) is asked only when keywords find nothing.
- The key is read from the HOTEL_KEY environment variable and is not stored in the code.
