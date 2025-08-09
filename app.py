from flask import Flask, request, render_template, jsonify
from rag_pipeline import generate_recipe # Import our AI function

# Initialize the Flask application
app = Flask(__name__)

# This route serves the main HTML page (the user interface)
@app.route('/')
def index():
    # This will look for a file named 'index.html' in the 'templates' folder
    return render_template('index.html')

# This route is the API endpoint that our webpage will call
@app.route('/api/get-recipe', methods=['POST'])
def get_recipe_api():
    # Get the ingredients sent from the webpage's request
    data = request.get_json()
    if not data or 'ingredients' not in data:
        return jsonify({'error': 'No ingredients provided'}), 400

    ingredients = data['ingredients']

    try:
        # Call our RAG function from the other file to get the recipe
        recipe = generate_recipe(ingredients)
        # Send the generated recipe back to the webpage
        return jsonify({'recipe': recipe})
    except Exception as e:
        # Handle any errors gracefully
        print(f"An error occurred: {e}")
        return jsonify({'error': 'Sorry, something went wrong on our end.'}), 500

# This allows us to run the app directly with "python app.py" for testing
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)