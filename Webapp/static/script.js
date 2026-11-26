
// =====================================
// ELEMENTS
// =====================================

const video = document.getElementById("camera");
const placeholder = document.getElementById("cameraPlaceholder");

const startButton = document.getElementById("startCamera");
const stopButton = document.getElementById("stopCamera");

const predictionElement = document.getElementById("prediction");
const confidenceText = document.getElementById("confidenceText");
const confidenceBar = document.getElementById("confidenceBar");

const translationElement = document.getElementById("translation");
const clearButton = document.getElementById("clearText");
const speakButton = document.getElementById("speakBtn");

const modeSelector = document.getElementById("recognitionMode");
const modeDescription = document.getElementById("modeDescription");


// =====================================
// VARIABLES
// =====================================

let cameraStream = null;
let predictionTimer = null;

let isPredicting = false;

let lastSign = "";
let lastSignTime = 0;

let translatedWords = [];

let dynamicFrames = [];

const SEQUENCE_LENGTH = 20;
const FRAME_INTERVAL = 150;

const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");


// =====================================
// MODE DESCRIPTIONS
// =====================================

const modeDescriptions = {
    original:
        "Recognizes your original trained hand gestures.",

    alphabet:
        "Recognizes static ASL alphabet gestures from A to Z.",

    dynamic:
        "Recognizes five dynamic words using 20 consecutive frames."
};


// =====================================
// CHANGE MODE
// =====================================

modeSelector.addEventListener("change", () => {

    dynamicFrames = [];

    lastSign = "";
    lastSignTime = 0;

    modeDescription.textContent =
        modeDescriptions[modeSelector.value];

    predictionElement.textContent = "—";
    confidenceText.textContent = "0%";
    confidenceBar.style.width = "0%";

});


// =====================================
// START CAMERA
// =====================================

startButton.addEventListener("click", async () => {

    try {

        cameraStream = await navigator.mediaDevices.getUserMedia({

            video: {
                width: 640,
                height: 480,
                facingMode: "user"
            },

            audio: false

        });

        video.srcObject = cameraStream;

        await video.play();

        video.style.display = "block";
        placeholder.style.display = "none";

        startButton.disabled = true;
        startButton.textContent = "Camera Running";

        dynamicFrames = [];

        predictionTimer = setInterval(
            sendFrame,
            FRAME_INTERVAL
        );

    } catch (error) {

        console.error("Camera error:", error);

        alert(
            "Camera access failed. Please allow camera permission."
        );

    }

});


// =====================================
// CAPTURE FRAME
// =====================================

function captureFrame() {

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    return canvas.toDataURL(
        "image/jpeg",
        0.7
    );

}


// =====================================
// MAIN FRAME PROCESSING
// =====================================

async function sendFrame() {

    if (
        !cameraStream ||
        video.readyState < 2 ||
        isPredicting
    ) {
        return;
    }

    const mode = modeSelector.value;

    const image = captureFrame();

    // Dynamic recognition
    if (mode === "dynamic") {

        dynamicFrames.push(image);

        if (dynamicFrames.length < SEQUENCE_LENGTH) {
            return;
        }

        const frames = [...dynamicFrames];

        dynamicFrames = [];

        await sendDynamicFrames(frames);

        return;
    }

    // Original and alphabet recognition
    await sendSingleFrame(image, mode);

}


// =====================================
// SINGLE FRAME PREDICTION
// =====================================

async function sendSingleFrame(image, mode) {

    isPredicting = true;

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                image: image,
                mode: mode
            })

        });

        if (!response.ok) {
            throw new Error("Prediction request failed");
        }

        const result = await response.json();

        processResult(result);

    } catch (error) {

        console.error("Prediction error:", error);

    } finally {

        isPredicting = false;

    }

}


// =====================================
// DYNAMIC WORD PREDICTION
// =====================================

async function sendDynamicFrames(frames) {

    isPredicting = true;

    predictionElement.textContent = "Analyzing movement...";

    confidenceText.textContent = "—";

    confidenceBar.style.width = "0%";

    try {

        const response = await fetch("/predict_dynamic", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                frames: frames
            })

        });

        if (!response.ok) {
            throw new Error("Dynamic prediction request failed");
        }

        const result = await response.json();

        processResult(result);

    } catch (error) {

        console.error("Dynamic prediction error:", error);

        predictionElement.textContent = "Prediction error";

    } finally {

        isPredicting = false;

    }

}


// =====================================
// PROCESS RESULT
// =====================================

function processResult(result) {

    if (result.detected) {

        showPrediction(
            result.prediction,
            result.confidence
        );

    } else {

        predictionElement.textContent =
            result.message || "No hand detected";

        confidenceText.textContent = "0%";

        confidenceBar.style.width = "0%";

    }

}


// =====================================
// DISPLAY PREDICTION
// =====================================

function showPrediction(sign, confidence) {

    predictionElement.textContent = sign;

    confidenceText.textContent =
        confidence + "%";

    confidenceBar.style.width =
        Math.max(
            0,
            Math.min(100, confidence)
        ) + "%";

    const now = Date.now();

    // Add a prediction to sentence
    if (
        confidence >= 70 &&
        sign !== lastSign &&
        now - lastSignTime > 1200
    ) {

        translatedWords.push(sign);

        translationElement.textContent =
            translatedWords.join(" ");

        lastSign = sign;

        lastSignTime = now;

    }

    // Allow the same sign again after a pause
    if (now - lastSignTime > 2500) {

        lastSign = "";

    }

}


// =====================================
// STOP CAMERA
// =====================================

function stopCamera() {

    if (predictionTimer) {

        clearInterval(predictionTimer);

        predictionTimer = null;

    }

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => {
            track.stop();
        });

        cameraStream = null;

    }

    video.srcObject = null;

    video.style.display = "none";

    placeholder.style.display = "flex";

    startButton.disabled = false;

    startButton.textContent = "▶ Start Camera";

    predictionElement.textContent = "—";

    confidenceText.textContent = "0%";

    confidenceBar.style.width = "0%";

    dynamicFrames = [];

    isPredicting = false;

}

stopButton.addEventListener("click", stopCamera);


// =====================================
// CLEAR TRANSLATION
// =====================================

clearButton.addEventListener("click", () => {

    translatedWords = [];

    translationElement.textContent =
        "Your translated text will appear here...";

    lastSign = "";

    lastSignTime = 0;

});


// =====================================
// TEXT TO SPEECH
// =====================================

speakButton.addEventListener("click", () => {

    const text = translatedWords.join(" ");

    if (!text) {

        alert("No translation available.");

        return;

    }

    window.speechSynthesis.cancel();

    const speech = new SpeechSynthesisUtterance(text);

    speech.lang = "en-US";

    speech.rate = 0.9;

    window.speechSynthesis.speak(speech);

});


// =====================================
// CLEANUP
// =====================================

window.addEventListener("pagehide", stopCamera);


// Initialize mode description
modeDescription.textContent =
    modeDescriptions[modeSelector.value];
