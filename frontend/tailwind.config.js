/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        grounded: '#16a34a',
        hallucinated: '#dc2626',
        unsupported: '#ca8a04',
      },
    },
  },
  plugins: [],
};
