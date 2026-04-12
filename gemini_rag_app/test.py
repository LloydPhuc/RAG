import google.generativeai as genai

genai.configure(api_key="AIzaSyD5SgjM0oJXr9LPHNfR6qByfhLx0mIs9xM")

for m in genai.list_models():
    print(m.name)