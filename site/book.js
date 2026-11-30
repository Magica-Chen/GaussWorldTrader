'use strict';

const contents = document.querySelector('.reader-contents');
const wideReader = window.matchMedia('(min-width: 901px)');
if (contents) {
  contents.open = wideReader.matches;
  wideReader.addEventListener('change', event => { contents.open = event.matches; });
  contents.addEventListener('click', event => {
    if (!wideReader.matches && event.target.closest('a')) contents.open = false;
  });
}

for (const formula of document.querySelectorAll('.math')) {
  katex.render(formula.textContent, formula, {
    displayMode: formula.classList.contains('display'),
    output: 'htmlAndMathml',
  });
}
