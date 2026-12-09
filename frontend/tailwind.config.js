/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "IBM Plex Sans", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "IBM Plex Mono", "ui-monospace", "monospace"],
      },
      colors: {
        lab: {
          bg: "#07090F",
          surface: "#0D121C",
          panel: "#111827",
          border: "#1E293B",
          cyan: "#22D3EE",
          violet: "#A78BFA",
          amber: "#F59E0B",
          emerald: "#34D399",
          rose: "#FB7185",
        },
      },
    },
  },
  plugins: [],
};
