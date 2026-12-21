import { useRouter } from "next/navigation"
import { ChevronLeft } from "lucide-react"

export function BackButton() {
    const router = useRouter()

    return (
        <button
            onClick={() => router.back()}
            className="flex items-center gap-2 text-muted-foreground hover:text-foreground transition"
        >
            <ChevronLeft className="w-5 h-5" />
            <span className="text-sm font-medium">Back</span>
        </button>
    )
}
