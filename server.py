from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
import json

app = Flask(__name__)
CORS(app)

# Load model and labels
MODEL_PATH = "ssl_model.keras"
LABELS_PATH = "labels.json"

model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, 'r') as f:
    label_map = json.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        sequence = data.get('sequence')
        
        if not sequence or len(sequence) != 30:
            return jsonify({'error': 'Invalid sequence length'}), 400
            
        input_data = np.expand_dims(np.array(sequence), axis=0)
        prediction = model.predict(input_data)
        
        # Get top result
        max_idx = np.argmax(prediction[0])
        score = float(prediction[0][max_idx])
        label = label_map[str(max_idx)]
        
        return jsonify({
            'label': label,
            'score': score
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5005, debug=True)
