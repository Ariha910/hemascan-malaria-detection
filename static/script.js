const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const actionSection = document.getElementById('actionSection');
const selectionInfo = document.getElementById('selectionInfo');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
const resultsContainer = document.getElementById('resultsContainer');
const resultsGrid = document.getElementById('resultsGrid');
const particlesContainer = document.getElementById('particles');

let currentFiles = [];

function createParticles() {
    for (let i = 0; i < 20; i++) {
        const particle = document.createElement('div');
        particle.classList.add('particle');
        const size = Math.random() * 30 + 10;
        particle.style.width = `${size}px`;
        particle.style.height = `${size}px`;
        particle.style.left = `${Math.random() * 100}vw`;
        particle.style.animationDuration = `${Math.random() * 10 + 10}s`;
        particle.style.animationDelay = `${Math.random() * 5}s`;
        
        const rand = Math.random();
        if (rand > 0.8) {
            particle.style.background = 'rgba(239, 68, 68, 0.05)';
        } else if (rand > 0.6) {
            particle.style.background = 'rgba(16, 185, 129, 0.05)';
        }
        
        particlesContainer.appendChild(particle);
    }
}
createParticles();

uploadArea.addEventListener('click', () => fileInput.click());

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
    if (e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) handleFiles(e.target.files);
});

clearBtn.addEventListener('click', resetUpload);

function handleFiles(files) {
    const newFiles = Array.from(files).filter(f => f.type.startsWith('image/'));
    if (newFiles.length === 0) {
        alert('Please select valid image files.');
        return;
    }
    
    currentFiles = newFiles;
    selectionInfo.textContent = `${currentFiles.length} image${currentFiles.length !== 1 ? 's' : ''} selected`;
    actionSection.style.display = 'block';
    resultsContainer.style.display = 'none';
    resultsGrid.innerHTML = '';
    
    analyzeBtn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Analyze Batch';
    analyzeBtn.disabled = false;
}

function resetUpload() {
    currentFiles = [];
    fileInput.value = '';
    actionSection.style.display = 'none';
    resultsContainer.style.display = 'none';
    resultsGrid.innerHTML = '';
}

analyzeBtn.addEventListener('click', async () => {
    if (currentFiles.length === 0) return;
    
    analyzeBtn.disabled = true;
    analyzeBtn.classList.add('analyzing');
    analyzeBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
    
    resultsContainer.style.display = 'block';
    resultsGrid.innerHTML = '';
    
    const gridItems = currentFiles.map((file) => {
        const item = document.createElement('div');
        item.className = 'grid-item';
        
        const imgContainer = document.createElement('div');
        imgContainer.className = 'grid-image-container';
        
        const img = document.createElement('img');
        img.className = 'grid-image';
        
        const loading = document.createElement('div');
        loading.className = 'grid-loading';
        loading.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i>';
        
        imgContainer.appendChild(img);
        imgContainer.appendChild(loading);
        
        const textDiv = document.createElement('div');
        textDiv.className = 'grid-text';
        
        item.appendChild(imgContainer);
        item.appendChild(textDiv);
        resultsGrid.appendChild(item);
        
        const reader = new FileReader();
        reader.onload = (e) => { img.src = e.target.result; };
        reader.readAsDataURL(file);
        
        return { file, uiText: textDiv, uiLoading: loading };
    });
    
    const promises = gridItems.map(item => processFile(item));
    await Promise.allSettled(promises);
    
    analyzeBtn.classList.remove('analyzing');
    analyzeBtn.innerHTML = '<i class="fa-solid fa-rotate-right"></i> Re-analyze Batch';
    analyzeBtn.disabled = false;
});

async function processFile(item) {
    const formData = new FormData();
    formData.append('file', item.file);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error();

        const data = await response.json();
        item.uiLoading.style.display = 'none';
        
        const confidenceStr = (data.confidence / 100).toFixed(2);
        item.uiText.innerHTML = `P: ${data.prediction}<br>(${confidenceStr})`;
        
        if (data.prediction === 'Parasitized') {
            item.uiText.classList.add('parasitized', 'visible');
        } else {
            item.uiText.classList.add('uninfected', 'visible');
        }

    } catch (error) {
        item.uiLoading.style.display = 'none';
        item.uiText.innerHTML = 'Error<br>failed';
        item.uiText.classList.add('parasitized', 'visible');
    }
}
