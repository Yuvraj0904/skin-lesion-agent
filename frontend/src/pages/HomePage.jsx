import { Link } from 'react-router-dom';
import { ArrowRight, Camera, BookOpen, Columns2 } from 'lucide-react';
import { useAuth } from '../context/AuthContext.jsx';
import { conditionNames } from '../features/lesions/conditions.js';

const steps = [
  [Camera, 'Take a photograph', 'Use even daylight and keep the spot in focus. Add a note about what you noticed.'],
  [BookOpen, 'Review your assessment', 'See the photo quality, six research scores and an attention map when available.'],
  [Columns2, 'Follow the same spot', 'Return to your history and compare two photographs side by side.'],
];

export function HomePage() {
  const { isAuthenticated } = useAuth();
  return <div className="landing">
    <section className="hero">
      <div className="hero-copy">
        <p className="eyebrow">Your personal skin journal</p>
        <h1>Keep a closer<br />eye on <em>your skin.</em></h1>
        <p className="lead">Photograph a spot, explore an AI-assisted assessment and keep a dated record to share with a healthcare professional.</p>
        <div className="actions">
          <Link className="btn primary" to={isAuthenticated ? '/lesions?new=1' : '/register'}>Start an assessment <ArrowRight /></Link>
          <a className="text-link" href="#how">How it works</a>
        </div>
      </div>
      <figure className="hero-photo"><img src="/skin-journal.webp" alt="A person photographing their forearm in daylight" fetchPriority="high" /></figure>
    </section>
    <section id="how" className="workflow">
      <div className="spread"><h2>From one photo to a history</h2><span className="eyebrow">How it works</span></div>
      <ol>{steps.map(([Icon,title,copy],i) => <li key={title}>
        <div className="spread"><Icon size={25} strokeWidth={1.6} /><span className="index">0{i+1}</span></div>
        <h3>{title}</h3><p>{copy}</p>
      </li>)}</ol>
    </section>
    <section className="scope"><h2>What the model can assess</h2>
      <div><p>It compares photographs with six categories. It cannot reliably recognize other skin conditions. The scores are uncalibrated and do not measure your chance of disease.</p>
        <ul>{Object.values(conditionNames).map(name => <li key={name}>{name}</li>)}</ul>
      </div>
    </section>
  </div>;
}
