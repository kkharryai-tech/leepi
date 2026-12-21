import type { Metadata } from 'next'
import { USE_CASES } from '@/data/use-cases'
import { UseCaseDetailLayout } from '@/components/marketing/use-case-detail-layout'

const useCase = USE_CASES.find(uc => uc.slug === 'education')!

export const metadata: Metadata = {
    title: 'Education — Leepi.ai',
    description: useCase.description,
    alternates: { canonical: '/use-cases/education' },
}

const FAQS = [
    {
        question: 'How does flashcard generation work?',
        answer:
            'The Flashcard Generator Studio workflow analyzes your uploaded material and produces flashcards with difficulty levels (easy, medium, hard). Cards are grounded in the source content with citation links. The frontend renders cards with a flip animation, and results can be exported to PDF. You can specify how many flashcards you want in your prompt, and the Smart Studio pipeline enforces that quantity through blueprint scaling and output validation.',
    },
    {
        question: 'Can I generate quizzes from my course material?',
        answer:
            'Yes. The Quiz Generator Studio workflow creates multiple-choice questions with answer explanations, all grounded in your uploaded sources. Questions include citation links to the specific document and section they are drawn from. Like flashcards, you can request a specific number of questions and the system validates the output against your request.',
    },
    {
        question: 'Does Leepi.ai support lecture recordings and video?',
        answer:
            'Audio files (MP3, WAV, M4A, OGG, FLAC) are transcribed via the OpenAI Whisper API with a 25 MB file limit. Video uploads are processed by extracting the audio track with ffmpeg for Whisper transcription and capturing keyframes for GPT-4o visual captioning. The combined transcript and frame descriptions become searchable knowledge alongside your other documents. Audio transcription is available on Starter tier and above; video processing requires Pro tier or higher.',
    },
]

export default function EducationPage() {
    return <UseCaseDetailLayout useCase={useCase} faqs={FAQS} />
}
