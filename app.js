const videoElement = document.getElementById('webcam');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');
const predictionText = document.getElementById('prediction');
const statusBadge = document.getElementById('status');

let pose;
let camera;
let model;
let labels;
let sequence = [];
const SEQUENCE_LENGTH = 30;

async function loadModel() {
    try {
        statusBadge.innerText = "Loading AI Model...";
        // We'll need to convert the .keras model to TF.js format
        // For now, setting up the infrastructure
        // model = await tf.loadLayersModel('model_js/model.json');

        const response = await fetch('labels.json');
        labels = await response.json();

        statusBadge.innerText = "Model Loaded";
    } catch (e) {
        console.error("Error loading model", e);
        statusBadge.innerText = "Waiting for Model Conversion";
    }
}

function onResults(results) {
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    // Draw the video frame
    canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);

    if (results.poseLandmarks) {
        // Draw landmarks
        drawConnectors(canvasCtx, results.poseLandmarks, POSE_CONNECTIONS,
            { color: '#6366f1', lineWidth: 2 });
        drawLandmarks(canvasCtx, results.poseLandmarks,
            { color: '#8b5cf6', lineWidth: 1, radius: 3 });

        // Extract landmarks for inference
        let frame = [];
        results.poseLandmarks.forEach(res => {
            frame.push(res.x, res.y, res.z);
        });

        sequence.push(frame);
        if (sequence.length > SEQUENCE_LENGTH) {
            sequence.shift();
        }

        if (sequence.length === SEQUENCE_LENGTH) {
            predict();
        }
    }
    canvasCtx.restore();
}

async function predict() {
    try {
        const response = await fetch('http://localhost:5005/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ sequence: sequence })
        });

        const result = await response.json();

        if (result.score > 0.5) {
            predictionText.innerText = result.label;
        }
    } catch (e) {
        console.error("Inference Error", e);
    }
}

async function init() {
    canvasElement.width = 640;
    canvasElement.height = 480;

    pose = new Pose({
        locateFile: (file) => {
            return `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`;
        }
    });

    pose.setOptions({
        modelComplexity: 1,
        smoothLandmarks: true,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    pose.onResults(onResults);

    camera = new Camera(videoElement, {
        onFrame: async () => {
            await pose.send({ image: videoElement });
        },
        width: 640,
        height: 480
    });

    statusBadge.innerText = "Camera Starting...";
    camera.start();

    await loadModel();
}

init();
