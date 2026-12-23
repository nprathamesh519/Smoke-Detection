import React from 'react';
import { motion } from 'framer-motion';
import {
  Camera,
  Film,
  HardDrive,
  HelpCircle,
  ShieldCheck,
  Smartphone,
  Sparkles,
} from 'lucide-react';

const GUIDE_TOPICS = [
  {
    icon: Sparkles,
    title: '1. What SmokeVision AI Does',
    body: 'SmokeVision AI uses a custom neural network (SmokeNet-Lite) trained on thousands of hazy and smoky pairs to gently restore contrast, edges, and visibility in light haze or thin smoke.',
  },
  {
    icon: Film,
    title: '2. How to Improve a Saved Video',
    body: 'Open "Improve a Video", drag in an MP4/AVI/MOV/MKV file, choose Standard quality (best for smooth laptop speed), and click Start AI Enhancement. Real frame progress appears live until your file is ready to compare and download.',
  },
  {
    icon: Camera,
    title: '3. How to Use Your Laptop Camera',
    body: 'Open "Live Camera", click Start Camera, and allow browser webcam access. The app sends frames cleanly to the local backend (up to two frames at once so your laptop stays fast) and displays original and enhanced video side by side.',
  },
  {
    icon: HelpCircle,
    title: '4. Natural Limits of Smoke Removal',
    body: 'Thick, completely opaque smoke physically blocks scene light. While the AI helps significantly in haze and light smoke, no camera software can invent hidden objects behind 100% solid smoke.',
  },
  {
    icon: HardDrive,
    title: '5. Local Storage vs Optional Cloud Backup',
    body: 'All datasets, trained weights, videos, and enhanced outputs stay privately on your laptop SSD. Supabase cloud backup is completely optional — seeing "Cloud Backup: Optional / Not Configured" does not affect video or camera enhancement.',
  },
  {
    icon: Smartphone,
    title: '6. How to Use Android IP Webcam over Wi-Fi',
    body: '1) Connect your Android phone and laptop to the same Wi-Fi. 2) Install "IP Webcam" from the Google Play Store on your phone, open it, scroll down, and tap "Start server". 3) Note the IPv4 address shown on your phone screen and add /video (for example: http://192.168.1.5:8080/video). 4) On the laptop, open Live Camera -> select "Android IP Webcam" -> paste that URL -> click Test Stream -> click Start Phone Stream. No APK, USB cable, or HTTPS certificate is required.',
  },
  {
    icon: ShieldCheck,
    title: '7. Troubleshooting Tips',
    body: 'If the header says "Backend Offline", launch SmokeVision AI with start_smokevision.bat. If webcam access fails, allow camera permission in your browser bar and make sure no other app is locking the webcam. For IP Webcam, verify both devices are on the same private Wi-Fi.',
  },
];

export const Help: React.FC = () => (
  <motion.div
    initial={{ opacity: 0, y: 8 }}
    animate={{ opacity: 1, y: 0 }}
    transition={{ duration: 0.2 }}
    className="space-y-6"
  >
    <div>
      <h2 className="text-2xl font-bold text-slate-900">Help & Beginner Guide</h2>
      <p className="mt-1 text-sm text-slate-600">
        Everything you need to know to operate SmokeVision AI without technical
        jargon.
      </p>
    </div>

    <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
      {GUIDE_TOPICS.map(({ icon: Icon, title, body }) => (
        <div key={title} className="ice-card rounded-2xl p-6 space-y-2.5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-50 text-blue-600 shrink-0">
              <Icon className="h-5 w-5" />
            </div>
            <h3 className="text-base font-semibold text-slate-900">{title}</h3>
          </div>
          <p className="text-sm text-slate-600 leading-relaxed">{body}</p>
        </div>
      ))}
    </div>
  </motion.div>
);
