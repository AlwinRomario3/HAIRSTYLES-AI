
import {
    FaceLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

let faceLandmarker;
let cameraStream;
let animationFrame;
let lastRequestedShape = "";

let measurementHistory = [];
let shapeHistory = [];

const video = document.getElementById("camera");
const canvas = document.getElementById("faceCanvas");
const ctx = canvas.getContext("2d");

const status = document.getElementById("status");
const faceShape = document.getElementById("faceShape");
const hairstyleList = document.getElementById("hairstyleList");


// LOAD AI MODEL
async function loadFaceModel() {
    status.textContent = "Loading AI model...";

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath: "/static/models/face_landmarker.task",
                delegate: "CPU"
            },
            runningMode: "VIDEO",
            numFaces: 1
        }
    );

    status.textContent = "AI model ready!";
}


// GET FACE MEASUREMENTS
function getFaceMeasurements(points) {
    const width = (a, b) =>
        Math.abs(points[a].x - points[b].x) * video.videoWidth;

    const length =
        Math.abs(points[10].y - points[152].y) * video.videoHeight;

    const forehead = width(103, 332);
    const cheeks = width(234, 454);
    const jaw = width(172, 397);

    if (!length || !forehead || !cheeks || !jaw) {
        return null;
    }

    return {
        lengthRatio: length / cheeks,
        foreheadRatio: forehead / cheeks,
        jawRatio: jaw / cheeks
    };
}


// CHECK WHETHER FACE IS FACING CAMERA
function isFaceFacingCamera(points) {
    const nose = points[1];
    const leftCheek = points[234];
    const rightCheek = points[454];

    const leftDistance = Math.abs(nose.x - leftCheek.x);
    const rightDistance = Math.abs(nose.x - rightCheek.x);

    const smallerDistance = Math.min(leftDistance, rightDistance);
    const largerDistance = Math.max(leftDistance, rightDistance);

    if (smallerDistance < 0.001) {
        return false;
    }

    const yawRatio = largerDistance / smallerDistance;

    const leftEye = points[33];
    const rightEye = points[263];

    const eyeAngle = Math.abs(
        Math.atan2(
            rightEye.y - leftEye.y,
            rightEye.x - leftEye.x
        ) * 180 / Math.PI
    );

    return yawRatio < 1.35 && eyeAngle < 12;
}


// AVERAGE MEASUREMENTS
function averageMeasurements(history) {
    const total = history.length;

    return {
        lengthRatio:
            history.reduce(
                (sum, item) => sum + item.lengthRatio, 0
            ) / total,

        foreheadRatio:
            history.reduce(
                (sum, item) => sum + item.foreheadRatio, 0
            ) / total,

        jawRatio:
            history.reduce(
                (sum, item) => sum + item.jawRatio, 0
            ) / total
    };
}


// ESTIMATE FACE SHAPE
function estimateFaceShape(m) {
    const {
        lengthRatio: length,
        foreheadRatio: forehead,
        jawRatio: jaw
    } = m;

    const widthDifference = Math.abs(forehead - jaw);

    console.log("Face measurements:", {
        length: length.toFixed(3),
        forehead: forehead.toFixed(3),
        jaw: jaw.toFixed(3)
    });

    // Oblong
    if (length >= 1.55) {
        return "Oblong";
    }

    // Heart
    if (
        forehead >= 0.88 &&
        jaw <= 0.82 &&
        forehead - jaw >= 0.10
    ) {
        return "Heart";
    }

    // Square
    if (
        length >= 1.25 &&
        length < 1.43 &&
        forehead >= 0.88 &&
        jaw >= 0.88 &&
        widthDifference <= 0.10
    ) {
        return "Square";
    }

    // Round
    if (
        length < 1.30 &&
        forehead >= 0.84 &&
        jaw >= 0.82
    ) {
        return "Round";
    }

    // Diamond
    if (
        forehead <= 0.82 &&
        jaw <= 0.82 &&
        widthDifference <= 0.12 &&
        length >= 1.30 &&
        length < 1.55
    ) {
        return "Diamond";
    }

    // Oval
    if (
        length >= 1.30 &&
        length < 1.55 &&
        forehead >= 0.82 &&
        forehead <= 1.00 &&
        jaw >= 0.80
    ) {
        return "Oval";
    }

    return "Uncertain";
}


// STABILISE FACE SHAPE
function getStableShape(shape) {
    shapeHistory.push(shape);

    if (shapeHistory.length > 15) {
        shapeHistory.shift();
    }

    const counts = {};

    shapeHistory.forEach(item => {
        counts[item] = (counts[item] || 0) + 1;
    });

    let bestShape = "Uncertain";
    let bestCount = 0;

    for (const [name, count] of Object.entries(counts)) {
        if (count > bestCount) {
            bestShape = name;
            bestCount = count;
        }
    }

    if (bestCount >= 8 && bestShape !== "Uncertain") {
        return bestShape;
    }

    return "Uncertain";
}


// LOAD HAIRSTYLE RECOMMENDATIONS
async function loadRecommendations(shape) {
    if (shape === lastRequestedShape) return;

    lastRequestedShape = shape;

    hairstyleList.innerHTML =
        "<p>Finding hairstyles for you... 💗</p>";

    try {
        const response = await fetch(
            `/api/recommendations/${encodeURIComponent(shape)}`
        );

        if (!response.ok) {
            throw new Error("Could not load recommendations");
        }

        const data = await response.json();

        hairstyleList.replaceChildren();

        if (!data.hairstyles.length) {
            hairstyleList.textContent =
                "No recommendations available.";
            return;
        }

        data.hairstyles.forEach(style => {
            const card = document.createElement("div");
            card.className = "hairstyle-card";

            // HAIRSTYLE IMAGE
            const image = document.createElement("img");

            image.src = `/static/${style.image}`;
            image.alt = style.name;
            image.className = "hairstyle-image";

            image.onerror = function () {
                this.alt = "Image not available";
                this.style.display = "none";

                console.error("Image not found:", this.src);
            };

            // HAIRSTYLE NAME
            const title = document.createElement("h3");
            title.textContent = style.name;

            // CATEGORY
            const category = document.createElement("p");
            category.textContent = style.category;

            card.appendChild(image);
            card.appendChild(title);
            card.appendChild(category);

            // YOUTUBE TUTORIAL
            if (style.video) {
                const button = document.createElement("button");

                button.textContent = "▶ Watch Tutorial";
                button.className = "tutorial-button";

                button.onclick = function () {
                    let player = card.querySelector(".tutorial-video");

                    if (player) {
                        player.remove();

                        button.textContent = "▶ Watch Tutorial";
                        return;
                    }

                    player = document.createElement("iframe");

                    player.className = "tutorial-video";
                    player.src = style.video + "?autoplay=1";
                    player.title = style.name + " Tutorial";
                    player.width = "100%";
                    player.height = "220";

                    player.allow =
                        "autoplay; encrypted-media; picture-in-picture";

                    player.allowFullscreen = true;

                    card.appendChild(player);

                    button.textContent = "✖ Close Tutorial";
                };

                card.appendChild(button);
            }

            hairstyleList.appendChild(card);
        });

    } catch (error) {
        console.error(error);

        hairstyleList.textContent =
            "Unable to load hairstyles. Please try again.";

        lastRequestedShape = "";
    }
}


// START CAMERA
async function startCamera() {
    try {
        if (cameraStream) {
            stopCamera();
        }

        if (!faceLandmarker) {
            await loadFaceModel();
        }

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "user"
            },
            audio: false
        });

        video.srcObject = cameraStream;

        await video.play();

        measurementHistory = [];
        shapeHistory = [];
        lastRequestedShape = "";

        status.textContent =
            "Camera started. Detecting your face...";

        detectFace();

    } catch (error) {
        console.error(error);

        status.textContent =
            "Camera or AI error: " + error.message;
    }
}


// DETECT FACE
function detectFace() {
    if (!faceLandmarker || video.readyState < 2) {
        animationFrame = requestAnimationFrame(detectFace);
        return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const results = faceLandmarker.detectForVideo(
        video,
        performance.now()
    );

    if (results.faceLandmarks.length > 0) {
        const points = results.faceLandmarks[0];

        // DRAW PINK FACE LANDMARKS
        for (const point of points) {
            ctx.beginPath();

            ctx.arc(
                point.x * canvas.width,
                point.y * canvas.height,
                1.5,
                0,
                2 * Math.PI
            );

            ctx.fillStyle = "#ff4fa3";
            ctx.fill();
        }

        // CHECK HEAD POSITION
        if (!isFaceFacingCamera(points)) {
            measurementHistory = [];
            shapeHistory = [];
            lastRequestedShape = "";

            faceShape.textContent =
                "Please look straight at the camera.";

            status.textContent =
                "Adjust your head position...";

        } else {
            const measurements = getFaceMeasurements(points);

            if (measurements) {
                measurementHistory.push(measurements);

                if (measurementHistory.length > 10) {
                    measurementHistory.shift();
                }

                if (measurementHistory.length === 10) {
                    const averaged =
                        averageMeasurements(measurementHistory);

                    const estimated =
                        estimateFaceShape(averaged);

                    const stableShape =
                        getStableShape(estimated);

                    if (stableShape === "Uncertain") {
                        faceShape.textContent =
                            "Analysing your face... Please wait.";

                    } else {
                        faceShape.textContent =
                            "Estimated face shape: " + stableShape;

                        loadRecommendations(stableShape);
                    }
                }
            }
        }

        status.textContent =
            "Face detected successfully! 💗";

    } else {
        status.textContent =
            "Please position your face inside the camera.";

        faceShape.textContent =
            "Waiting for face analysis...";

        measurementHistory = [];
        shapeHistory = [];
        lastRequestedShape = "";
    }

    animationFrame = requestAnimationFrame(detectFace);
}


// STOP CAMERA
function stopCamera() {
    if (animationFrame) {
        cancelAnimationFrame(animationFrame);
        animationFrame = null;
    }

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    video.srcObject = null;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    measurementHistory = [];
    shapeHistory = [];
    lastRequestedShape = "";

    status.textContent = "Camera stopped.";

    faceShape.textContent =
        "Waiting for face analysis...";

    hairstyleList.innerHTML =
        "<p>Start your camera to discover your hairstyles.</p>";
}


// MAKE CAMERA BUTTONS AVAILABLE TO HTML
window.startCamera = startCamera;
window.stopCamera = stopCamera;
