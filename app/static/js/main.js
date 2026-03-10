// Main JavaScript for audio classification UI

const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const audioPlayer = document.getElementById('audioPlayer');
const removeFileBtn = document.getElementById('removeFile');
const predictBtn = document.getElementById('predictBtn');
const loading = document.getElementById('loading');
const resultsSection = document.getElementById('resultsSection');
const resultsGrid = document.getElementById('resultsGrid');
const error = document.getElementById('error');
const errorMessage = document.getElementById('errorMessage');

let currentFile = null;

// Upload area click
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

// File input change
fileInput.addEventListener('change', (e) => {
    handleFile(e.target.files[0]);
});

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) {
        handleFile(file);
    }
});

// Handle file selection
function handleFile(file) {
    if (!file) return;
    
    // Check file type
    const allowedTypes = ['audio/wav', 'audio/mpeg', 'audio/flac', 'audio/ogg', 'audio/mp4', 'audio/aac'];
    const fileExtension = file.name.split('.').pop().toLowerCase();
    const allowedExtensions = ['wav', 'mp3', 'flac', 'ogg', 'm4a', 'aac'];
    
    if (!allowedExtensions.includes(fileExtension)) {
        showError('Invalid file type. Please upload an audio file (WAV, MP3, FLAC, OGG, M4A, AAC).');
        return;
    }
    
    // Check file size (50MB limit)
    if (file.size > 50 * 1024 * 1024) {
        showError('File size exceeds 50MB limit.');
        return;
    }
    
    currentFile = file;
    fileName.textContent = file.name;
    
    // Create audio preview URL
    const audioUrl = URL.createObjectURL(file);
    audioPlayer.src = audioUrl;
    
    // Show file info and enable predict button
    fileInfo.style.display = 'block';
    predictBtn.disabled = false;
    
    // Hide previous results and errors
    resultsSection.style.display = 'none';
    error.style.display = 'none';
}

// Remove file
removeFileBtn.addEventListener('click', () => {
    currentFile = null;
    fileInput.value = '';
    fileInfo.style.display = 'none';
    audioPlayer.src = '';
    predictBtn.disabled = true;
    resultsSection.style.display = 'none';
    error.style.display = 'none';
});

// Predict button
predictBtn.addEventListener('click', async () => {
    if (!currentFile) return;
    
    // Get selected model from dropdown
    const modelSelect = document.getElementById('modelSelect');
    const selectedModel = modelSelect.value;
    
    if (!selectedModel) {
        showError('Please select a model.');
        return;
    }
    
    // Show loading, hide results
    loading.style.display = 'block';
    resultsSection.style.display = 'none';
    error.style.display = 'none';
    predictBtn.disabled = true;
    
    try {
        // Create form data
        const formData = new FormData();
        formData.append('file', currentFile);
        // Add selected model
        formData.append('model', selectedModel);
        
        // Send request
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Prediction failed');
        }
        
        // Display results
        displayResults(data.predictions);
        
    } catch (err) {
        showError(err.message || 'An error occurred during prediction');
    } finally {
        loading.style.display = 'none';
        predictBtn.disabled = false;
    }
});

// Display results
function displayResults(predictions) {
    resultsGrid.innerHTML = '';
    
    // Display only the models that were selected and returned
    Object.keys(predictions).forEach(modelName => {
        const prediction = predictions[modelName];
        
        if (!prediction || prediction.error) {
            // Skip models with errors
            return;
        }
        
        const card = document.createElement('div');
        card.className = `result-card ${prediction.prediction.toLowerCase()}`;
        
        const isAI = prediction.prediction === 'AI';
        const confidence = prediction.confidence;
        const humanProb = prediction.probabilities.Human;
        const aiProb = prediction.probabilities.AI;
        
        card.innerHTML = `
            <div class="model-name">${modelName}</div>
            <div class="prediction ${prediction.prediction.toLowerCase()}">
                ${prediction.prediction}
            </div>
            <div class="confidence">
                Confidence: ${(confidence * 100).toFixed(1)}%
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill ${prediction.prediction.toLowerCase()}" 
                     style="width: ${confidence * 100}%"></div>
            </div>
            <div class="probabilities">
                <div class="prob-item">
                    <span>Human:</span>
                    <span>${(humanProb * 100).toFixed(1)}%</span>
                </div>
                <div class="prob-item">
                    <span>AI:</span>
                    <span>${(aiProb * 100).toFixed(1)}%</span>
                </div>
            </div>
        `;
        
        resultsGrid.appendChild(card);
    });
    
    resultsSection.style.display = 'block';
}

// Show error
function showError(message) {
    errorMessage.textContent = message;
    error.style.display = 'block';
    resultsSection.style.display = 'none';
}

