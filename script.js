document.addEventListener('DOMContentLoaded', () => {
    // --- Element Selectors ---
    const customModelBtn = document.getElementById('customModelBtn');
    const t5ModelBtn = document.getElementById('t5ModelBtn');
    const articleInput = document.getElementById('articleInput');
    const summarizeBtn = document.getElementById('summarizeBtn');
    const summaryContainer = document.getElementById('summary-container');
    const summaryOutput = document.getElementById('summaryOutput');
    const loader = document.getElementById('loader');
    const charCounter = document.getElementById('charCounter');
    const copyBtn = document.getElementById('copyBtn');
    const summaryStats = document.getElementById('summaryStats');
    const errorContainer = document.getElementById('errorContainer');

    // --- Configuration ---
    const API_ENDPOINT = 'http://127.0.0.1:5000/summarize';
    const MAX_CHARS = 5000;
    let activeModel = 'custom';

    // --- Event Listeners ---
    customModelBtn.addEventListener('click', () => setModel('custom'));
    t5ModelBtn.addEventListener('click', () => setModel('t5'));
    summarizeBtn.addEventListener('click', handleSummarize);
    
    articleInput.addEventListener('input', () => {
        const charCount = articleInput.value.length;
        charCounter.textContent = `${charCount} / ${MAX_CHARS}`;
        charCounter.style.color = charCount > MAX_CHARS ? '#ff6464' : '';
    });

    copyBtn.addEventListener('click', () => {
        navigator.clipboard.writeText(summaryOutput.textContent).then(() => {
            copyBtn.textContent = 'Copied!';
            setTimeout(() => {
                copyBtn.innerHTML = `
                    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" fill="currentColor" viewBox="0 0 16 16">
                        <path d="M4 1.5H3a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V9.5a.5.5 0 0 1 1 0V11.5a3 3 0 0 1-3 3H3a3 3 0 0 1-3-3v-8a3 3 0 0 1 3-3h1a.5.5 0 0 1 0 1z"/>
                        <path d="M10.5 1.5a.5.5 0 0 1 .5-.5h3a.5.5 0 0 1 .5.5v3a.5.5 0 0 1-1 0V2.707L8.354 7.854a.5.5 0 1 1-.708-.708L12.293 2.5H10.5a.5.5 0 0 1-.5-.5z"/>
                    </svg>
                    Copy`;
            }, 2000);
        });
    });

    // --- Main Functions ---
    function setModel(model) {
        activeModel = model;
        customModelBtn.classList.toggle('active', model === 'custom');
        t5ModelBtn.classList.toggle('active', model === 't5');
    }

    function showError(message) {
        errorContainer.textContent = message;
        errorContainer.classList.remove('hidden');
    }

    async function handleSummarize() {
        const articleText = articleInput.value.trim();
        errorContainer.classList.add('hidden');
        summaryContainer.classList.add('hidden');

        if (!articleText) { showError("Please enter some text to summarize."); return; }
        if (articleText.length > MAX_CHARS) { showError(`Text exceeds the ${MAX_CHARS} character limit.`); return; }

        loader.classList.remove('hidden');
        summarizeBtn.disabled = true;
        summarizeBtn.textContent = 'Summarizing...';

        try {
            const response = await fetch(API_ENDPOINT, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: articleText, model: activeModel }),
            });
            const result = await response.json();
            if (!response.ok) { throw new Error(result.error || `HTTP error! Status: ${response.status}`); }
            
            summaryContainer.classList.remove('hidden');
            const originalWords = articleText.split(/\s+/).filter(Boolean).length;
            const summaryWords = result.summary.split(/\s+/).filter(Boolean).length;
            const reduction = originalWords > 0 ? 100 - Math.round((summaryWords / originalWords) * 100) : 0;
            summaryStats.textContent = `Original: ${originalWords} words | Summary: ${summaryWords} words | Reduction: ${reduction}%`;
            
            typeWriterEffect(result.summary, summaryOutput);
        } catch (error) {
            console.error("Summarization Error:", error);
            showError(error.message);
        } finally {
            loader.classList.add('hidden');
            summarizeBtn.disabled = false;
            summarizeBtn.textContent = 'Summarize';
        }
    }
    
    function typeWriterEffect(text, element) {
        let i = 0;
        element.textContent = '';
        function type() {
            if (i < text.length) {
                element.textContent += text.charAt(i);
                i++;
                setTimeout(type, 15);
            }
        }
        type();
    }
});