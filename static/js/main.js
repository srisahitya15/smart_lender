document.addEventListener('DOMContentLoaded', () => {
    // 1. Mouse-following glow effect on cards
    const cards = document.querySelectorAll('.scenario-card');
    cards.forEach(card => {
        card.addEventListener('mousemove', e => {
            const rect = card.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            card.style.setProperty('--x', `${x}px`);
            card.style.setProperty('--y', `${y}px`);
        });
    });

    // 2. Prediction Form Submissions, Validation, and Loaders
    const predictForm = document.getElementById('predictForm');
    const loadingOverlay = document.getElementById('loadingOverlay');
    
    if (predictForm) {
        predictForm.addEventListener('submit', (e) => {
            // Basic values validation
            const applicantIncome = parseFloat(document.getElementById('ApplicantIncome').value);
            const coapplicantIncome = parseFloat(document.getElementById('CoapplicantIncome').value);
            const loanAmount = parseFloat(document.getElementById('LoanAmount').value);
            const term = parseFloat(document.getElementById('Loan_Amount_Term').value);
            
            let errors = [];
            
            if (isNaN(applicantIncome) || applicantIncome < 0) {
                errors.push("Applicant Income must be a positive number.");
            }
            if (isNaN(coapplicantIncome) || coapplicantIncome < 0) {
                errors.push("Coapplicant Income must be a non-negative number.");
            }
            if (isNaN(loanAmount) || loanAmount <= 0) {
                errors.push("Loan Amount must be a positive number.");
            }
            if (isNaN(term) || term <= 0) {
                errors.push("Loan Term must be a positive number.");
            }
            
            if (errors.length > 0) {
                e.preventDefault();
                alert("Validation Errors:\n" + errors.join("\n"));
                return;
            }
            
            // Show Loader and progress
            if (loadingOverlay) {
                loadingOverlay.classList.add('active');
                
                const progressText = document.getElementById('progressText');
                const steps = [
                    "Parsing application parameters...",
                    "Cleaning and structuring data inputs...",
                    "Invoking pre-fitted StandardScaler...",
                    "Evaluating across ensemble estimators...",
                    "Calculating classification confidence...",
                    "Generating underwriting recommendations..."
                ];
                
                let stepIdx = 0;
                const interval = setInterval(() => {
                    if (stepIdx < steps.length) {
                        if (progressText) {
                            progressText.textContent = steps[stepIdx];
                        }
                        stepIdx++;
                    } else {
                        clearInterval(interval);
                    }
                }, 400);
            }
        });
    }
});
