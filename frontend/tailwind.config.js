/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Agent colors (Perplexity UI)
        chat: {
          DEFAULT: '#0066FF',
          hover: '#0052CC',
        },
        research: {
          DEFAULT: '#8B5CF6',
          hover: '#7C3AED',
        },
        finance: {
          DEFAULT: '#10B981',
          hover: '#059669',
        },
        // Existing shadcn/ui colors
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        primary: {
          DEFAULT: "hsl(var(--primary))",
          foreground: "hsl(var(--primary-foreground))",
          50: '#fff5f0',
          100: '#ffe4d6',
          200: '#ffcaad',
          300: '#ffb088',   // Peach
          400: '#ff8b5c',
          500: '#ff6b35',   // Main Leepi orange
          600: '#e55a25',
          700: '#bf4519',
          800: '#993614',
          900: '#7a2c11',
          950: '#42170a',
        },
        // Orange color scale (explicit, matches primary)
        orange: {
          50: '#fff5f0',
          100: '#ffe4d6',
          200: '#ffcaad',
          300: '#ffb088',   // Peach
          400: '#ff8b5c',
          500: '#ff6b35',   // Main Leepi orange
          600: '#e55a25',
          700: '#bf4519',
          800: '#993614',
          900: '#7a2c11',
          950: '#42170a',
        },
        // Brand extended colors
        peach: {
          DEFAULT: '#ffb088',
          50: '#fff5f0',
          100: '#ffe4d6',
          200: '#ffcaad',
          300: '#ffb088',
          400: '#ff9966',
          500: '#ff8044',
        },
        lavender: {
          DEFAULT: '#c3a6ff',
          50: '#f5f0ff',
          100: '#ede5ff',
          200: '#ddd0ff',
          300: '#c3a6ff',
          400: '#a67dff',
          500: '#8b5cf6',
        },
        ink: {
          DEFAULT: '#1a1a2e',
          light: '#2a2a4e',
          dark: '#0f0f1e',
        },
        secondary: {
          DEFAULT: "hsl(var(--secondary))",
          foreground: "hsl(var(--secondary-foreground))",
        },
        destructive: {
          DEFAULT: "hsl(var(--destructive))",
          foreground: "hsl(var(--destructive-foreground))",
        },
        muted: {
          DEFAULT: "hsl(var(--muted))",
          foreground: "hsl(var(--muted-foreground))",
        },
        accent: {
          DEFAULT: "hsl(var(--accent))",
          foreground: "hsl(var(--accent-foreground))",
        },
        popover: {
          DEFAULT: "hsl(var(--popover))",
          foreground: "hsl(var(--popover-foreground))",
        },
        card: {
          DEFAULT: "hsl(var(--card))",
          foreground: "hsl(var(--card-foreground))",
        },
      },
      borderRadius: {
        none: '0px',
        sm: '2px',
        lg: "var(--radius)",
        md: "calc(var(--radius) - 2px)",
      },
      boxShadow: {
        sm: 'var(--shadow-sm)',
        md: 'var(--shadow-md)',
        lg: 'var(--shadow-lg)',
        xl: 'var(--shadow-xl)',
        glow: 'var(--shadow-glow)',
        'glow-strong': 'var(--shadow-glow-strong)',
      },
      fontFamily: {
        sans: ['var(--font-inter)', 'Inter', 'system-ui', 'sans-serif'],
        display: ['var(--font-display)', '"Patrick Hand"', 'cursive'],
      },
      keyframes: {
        "accordion-down": {
          from: { height: "0" },
          to: { height: "var(--radix-accordion-content-height)" },
        },
        "accordion-up": {
          from: { height: "var(--radix-accordion-content-height)" },
          to: { height: "0" },
        },
      },
      animation: {
        "accordion-down": "accordion-down 0.2s ease-out",
        "accordion-up": "accordion-up 0.2s ease-out",
      },
    },
  },
  plugins: [
    require("tailwindcss-animate"),
    require("@tailwindcss/typography"),
  ],
}
