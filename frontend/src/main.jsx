
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import App from "./App.jsx";
import "./styles.css";

// Find the root element in index.html
const rootElement = document.getElementById("root");

if (!rootElement) {
  throw new Error("Root element not found in index.html");
}

// Initialize the Aegis React application
createRoot(rootElement).render(
  <StrictMode>
    <App />
  </StrictMode>
);
